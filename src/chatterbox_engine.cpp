#include "tts-cpp/chatterbox/engine.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "chatterbox_t3_internal.h"
#include "gpt2_bpe.h"
#include "npy.h"
#include "mtl_tokenizer.h"
#include "t3_mtl.h"
#include "tts-cpp/chatterbox/s3gen_pipeline.h"
#include "voice_encoder.h"
#include "voice_features.h"

namespace tts_cpp::chatterbox {

using namespace detail;

namespace {

int resolve_thread_count(int requested) {
    if (requested > 0) return requested;
    const int hw = (int) std::thread::hardware_concurrency();
    return hw > 0 ? std::min(hw, 4) : 4;
}

void wait_for_preload(std::thread & t) {
    if (t.joinable()) t.join();
}

} // namespace

struct Engine::Impl {
    EngineOptions opts;

    chatterbox_model     model{};
    ggml_gallocr_t       allocr = nullptr;
    std::thread          s3gen_preload_thread;

    // One voice: what T3 is conditioned on (speaker_emb, cond_tokens) and
    // what S3Gen is prompted with (the other three).  An empty member means
    // "keep the built-in value".
    struct VoiceData {
        std::vector<float>   speaker_emb;
        std::vector<int32_t> cond_tokens;
        std::vector<float>   prompt_feat;
        int                  prompt_feat_rows = 0;
        std::vector<float>   embedding;
        std::vector<int32_t> prompt_token;
    };

    // The built-in voice as loaded from the T3 GGUF, kept so a voice
    // installed later can be undone.
    std::vector<float>   builtin_se;
    std::vector<int32_t> builtin_ct;
    ggml_tensor *        builtin_ct_tensor = nullptr;
    int32_t              builtin_cond_len  = 0;

    mtl_tokenizer        mtl_tok;
    bool                 is_mtl = false;

    // Baked voice-conditioning state.  Populated at construction when
    // `reference_audio` or `voice_dir` is set, then reused by every
    // synthesize() call so we never re-run VoiceEncoder / CAMPPlus /
    // S3TokenizerV2 / mel extraction more than once.
    bool                 voice_overridden = false;
    std::vector<float>   s3gen_prompt_feat;
    int                  s3gen_prompt_feat_rows = 0;
    std::vector<float>   s3gen_embedding;
    std::vector<int32_t> s3gen_prompt_token;

    std::atomic<bool>    cancel_flag{false};

    explicit Impl(const EngineOptions & o)
        : opts(o) {
        if (opts.t3_gguf_path.empty()) {
            throw std::runtime_error("Engine: t3_gguf_path is required");
        }
        if (opts.s3gen_gguf_path.empty()) {
            throw std::runtime_error("Engine: s3gen_gguf_path is required");
        }
        if (!std::filesystem::exists(opts.t3_gguf_path)) {
            throw std::runtime_error("Engine: T3 GGUF not found: " + opts.t3_gguf_path);
        }
        if (!std::filesystem::exists(opts.s3gen_gguf_path)) {
            throw std::runtime_error("Engine: S3Gen GGUF not found: " + opts.s3gen_gguf_path);
        }
        if (!opts.reference_audio.empty() &&
            !std::filesystem::exists(opts.reference_audio)) {
            throw std::runtime_error("Engine: reference_audio not found: " + opts.reference_audio);
        }
        if (!opts.voice_dir.empty() &&
            !std::filesystem::is_directory(opts.voice_dir)) {
            throw std::runtime_error("Engine: voice_dir not found: " + opts.voice_dir);
        }

        ggml_time_init();
        g_log_verbose = opts.verbose ? 1 : 0;
        ggml_log_set(chatterbox_log_cb, nullptr);

        if (!opts.reference_audio.empty() &&
            !validate_reference_audio(opts.reference_audio)) {
            throw std::runtime_error("Engine: reference_audio failed validation: " + opts.reference_audio);
        }

        if (!load_model_gguf(opts.t3_gguf_path, model, opts.n_ctx, opts.n_gpu_layers)) {
            throw std::runtime_error("Engine: failed to load T3 GGUF: " + opts.t3_gguf_path);
        }

        is_mtl = (model.hparams.variant == CHBX_VARIANT_MTL);
        if (is_mtl) {
            if (model.mtl_tokenizer_json.empty() ||
                !mtl_tok.load_from_json(model.mtl_tokenizer_json)) {
                free_model();
                throw std::runtime_error(
                    "Engine: t3_mtl GGUF has no usable embedded tokenizer; "
                    "re-run scripts/convert-t3-mtl-to-gguf.py");
            }
            if (!opts.language.empty() && !mtl_tok.is_language_supported(opts.language)) {
                free_model();
                throw std::runtime_error("Engine: unsupported language: " + opts.language);
            }
        }

        // Snapshot the built-in voice before anything overrides it.
        builtin_ct_tensor = model.builtin_cond_prompt_tokens;
        builtin_cond_len  = model.hparams.cond_prompt_len;
        builtin_se.resize((size_t) ggml_nelements(model.builtin_speaker_emb));
        ggml_backend_tensor_get(model.builtin_speaker_emb, builtin_se.data(), 0,
                                ggml_nbytes(model.builtin_speaker_emb));
        builtin_ct.resize((size_t) ggml_nelements(builtin_ct_tensor));
        ggml_backend_tensor_get(builtin_ct_tensor, builtin_ct.data(), 0,
                                ggml_nbytes(builtin_ct_tensor));

        s3gen_preload_thread = std::thread([path = opts.s3gen_gguf_path,
                                            ngpu = opts.n_gpu_layers]() {
            s3gen_preload(path, ngpu);
        });

        allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.backend));
        if (!allocr) {
            wait_for_preload(s3gen_preload_thread);
            s3gen_unload();
            free_model();
            throw std::runtime_error("Engine: ggml_gallocr_new failed");
        }

        try {
            bake_voice_conditioning();
        } catch (...) {
            wait_for_preload(s3gen_preload_thread);
            s3gen_unload();
            if (allocr) { ggml_gallocr_free(allocr); allocr = nullptr; }
            free_model();
            throw;
        }
    }

    ~Impl() {
        wait_for_preload(s3gen_preload_thread);
        // Release the S3Gen cache (which holds its own backend + buffers)
        // BEFORE freeing the T3 backend.  If we don't, the cache's
        // backend resources get torn down by static destructors at
        // process exit, after ggml-metal's global device has already
        // been finalised, tripping its "rsets count == 0" assertion.
        s3gen_unload();
        if (allocr) {
            ggml_gallocr_free(allocr);
            allocr = nullptr;
        }
        free_model();
    }

    Impl(const Impl &)             = delete;
    Impl & operator=(const Impl &) = delete;

    void free_model() {
        // Pull (buffer_stack, ctx_stack) out of the process-wide t3_stack_registry
        // BEFORE freeing them locally — otherwise the atexit hook installed
        // by load_model_gguf_mtl on non-CPU backends would later double-free
        // (or, worse, ggml_backend_buffer_free a buffer whose backend has
        // already been destroyed below).  Mirrors the free_t3 lambda in
        // src/chatterbox_cli.cpp.  No-op on CPU backends and on Turbo
        // (those code paths never allocate buffer_stack / ctx_stack).
        if (model.buffer_stack || model.ctx_stack) {
            t3_stack_unregister(model.buffer_stack, model.ctx_stack);
        }
        if (model.buffer_w)        { ggml_backend_buffer_free(model.buffer_w);        model.buffer_w        = nullptr; }
        if (model.buffer_kv)       { ggml_backend_buffer_free(model.buffer_kv);       model.buffer_kv       = nullptr; }
        if (model.buffer_stack)    { ggml_backend_buffer_free(model.buffer_stack);    model.buffer_stack    = nullptr; }
        if (model.buffer_override) { ggml_backend_buffer_free(model.buffer_override); model.buffer_override = nullptr; }
        if (model.backend)         { ggml_backend_free(model.backend);                model.backend         = nullptr; }
        if (model.ctx_w)           { ggml_free(model.ctx_w);                          model.ctx_w           = nullptr; }
        if (model.ctx_kv)          { ggml_free(model.ctx_kv);                         model.ctx_kv          = nullptr; }
        if (model.ctx_stack)       { ggml_free(model.ctx_stack);                      model.ctx_stack       = nullptr; }
        if (model.ctx_override)    { ggml_free(model.ctx_override);                   model.ctx_override    = nullptr; }
    }

    // Reads the .npy files present in `dir` (the --save-voice layout).
    static VoiceData load_voice_dir(const std::string & dir) {
        VoiceData v;
        const std::string se_path  = dir + "/speaker_emb.npy";
        const std::string ct_path  = dir + "/cond_prompt_speech_tokens.npy";
        const std::string emb_path = dir + "/embedding.npy";
        const std::string pt_path  = dir + "/prompt_token.npy";
        const std::string pf_path  = dir + "/prompt_feat.npy";
        if (std::filesystem::exists(se_path)) {
            npy_array a = npy_load(se_path);
            v.speaker_emb.assign(npy_as_f32(a), npy_as_f32(a) + a.n_elements());
        }
        if (std::filesystem::exists(ct_path)) {
            npy_array a = npy_load(ct_path);
            v.cond_tokens.assign(npy_as_i32(a), npy_as_i32(a) + a.n_elements());
        }
        if (std::filesystem::exists(emb_path)) {
            npy_array a = npy_load(emb_path);
            v.embedding.assign(npy_as_f32(a), npy_as_f32(a) + a.n_elements());
        }
        if (std::filesystem::exists(pt_path)) {
            npy_array a = npy_load(pt_path);
            v.prompt_token.assign(npy_as_i32(a), npy_as_i32(a) + a.n_elements());
        }
        if (std::filesystem::exists(pf_path)) {
            npy_array a = npy_load(pf_path);
            v.prompt_feat.assign(npy_as_f32(a), npy_as_f32(a) + a.n_elements());
            // prompt_feat.npy shape is (T_mel, 80)
            if (a.shape.size() >= 1) v.prompt_feat_rows = (int) a.shape[0];
        }
        return v;
    }

    // One-file voice profile: the magic, then each tensor as
    //   u8 kind (0 = f32, 1 = i32) | u32 rows | u64 count | count * 4 bytes
    // in the order speaker_emb, cond_tokens, embedding, prompt_token,
    // prompt_feat (rows = mel frames for prompt_feat, 0 elsewhere).
    // Little-endian, as every platform ggml runs on.
    static constexpr const char * kVoiceMagic = "CBXVOICE1\n";

    static void write_voice_file(const std::string & path, const VoiceData & v) {
        const std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) throw std::runtime_error("Engine: cannot write " + tmp);
            f.write(kVoiceMagic, (std::streamsize) std::strlen(kVoiceMagic));
            auto put = [&f](uint8_t kind, uint32_t rows, const void * data, uint64_t count) {
                f.write((const char *) &kind, 1);
                f.write((const char *) &rows, 4);
                f.write((const char *) &count, 8);
                f.write((const char *) data, (std::streamsize) (count * 4));
            };
            put(0, 0, v.speaker_emb.data(),  v.speaker_emb.size());
            put(1, 0, v.cond_tokens.data(),  v.cond_tokens.size());
            put(0, 0, v.embedding.data(),    v.embedding.size());
            put(1, 0, v.prompt_token.data(), v.prompt_token.size());
            put(0, (uint32_t) v.prompt_feat_rows, v.prompt_feat.data(), v.prompt_feat.size());
            if (!f) throw std::runtime_error("Engine: write failed: " + tmp);
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            std::filesystem::remove(path, ec);
            std::filesystem::rename(tmp, path, ec);
            if (ec) throw std::runtime_error("Engine: cannot write " + path);
        }
    }

    static VoiceData read_voice_file(const std::string & path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Engine: voice file not found: " + path);
        const size_t magic_len = std::strlen(kVoiceMagic);
        std::string magic(magic_len, '\0');
        f.read(magic.data(), (std::streamsize) magic_len);
        if (!f || magic != kVoiceMagic) {
            throw std::runtime_error("Engine: not a voice file: " + path);
        }
        // Far above any real profile (prompt_feat of a 10 s reference is
        // about 80k floats): refuses a damaged count before allocating.
        constexpr uint64_t kMaxCount = 16u * 1024u * 1024u;
        VoiceData v;
        auto get = [&](uint8_t want, uint32_t & rows, void * (*alloc)(void *, uint64_t), void * ctx) {
            uint8_t kind = 0; uint64_t count = 0;
            f.read((char *) &kind, 1);
            f.read((char *) &rows, 4);
            f.read((char *) &count, 8);
            if (!f || kind != want || count > kMaxCount) {
                throw std::runtime_error("Engine: damaged voice file: " + path);
            }
            void * dst = alloc(ctx, count);
            f.read((char *) dst, (std::streamsize) (count * 4));
            if (!f) throw std::runtime_error("Engine: truncated voice file: " + path);
        };
        auto alloc_f = [](void * ctx, uint64_t n) -> void * {
            auto * vec = (std::vector<float> *) ctx; vec->resize((size_t) n); return vec->data();
        };
        auto alloc_i = [](void * ctx, uint64_t n) -> void * {
            auto * vec = (std::vector<int32_t> *) ctx; vec->resize((size_t) n); return vec->data();
        };
        uint32_t rows = 0;
        get(0, rows, alloc_f, &v.speaker_emb);
        get(1, rows, alloc_i, &v.cond_tokens);
        get(0, rows, alloc_f, &v.embedding);
        get(1, rows, alloc_i, &v.prompt_token);
        get(0, rows, alloc_f, &v.prompt_feat);
        v.prompt_feat_rows = (int) rows;
        if (v.prompt_feat_rows < 0 ||
            (size_t) v.prompt_feat_rows * 80 != v.prompt_feat.size()) {
            throw std::runtime_error("Engine: damaged voice file: " + path);
        }
        return v;
    }

    // Fills whatever `v` still lacks from `reference_audio`, with the
    // loaded models.  Needs the built-in cond length, so it must not run
    // while a voice with another length is installed (callers restore the
    // built-in voice first, or pass the built-in length explicitly).
    void compute_voice(const std::string & reference_audio, VoiceData & v) {
        const int n_threads = resolve_thread_count(opts.n_threads);

        if (v.speaker_emb.empty()) {
            voice_encoder_weights vew;
            if (voice_encoder_load(opts.t3_gguf_path, vew)) {
                std::vector<float> wav;
                int sr = 0;
                if (!wav_load(reference_audio, wav, sr)) {
                    throw std::runtime_error("Engine: failed to load reference_audio");
                }
                normalise_lufs(wav, sr, -27.0);
                if (sr != 16000) wav = resample_sinc(wav, sr, 16000);
                if (!voice_encoder_embed(wav, vew, model.backend, v.speaker_emb)) {
                    throw std::runtime_error("Engine: VoiceEncoder forward failed");
                }
            }
        }

        std::vector<int32_t> prompt_token_from_ref;
        if (v.cond_tokens.empty()) {
            std::vector<int32_t> cond_tokens;
            if (compute_speech_tokens_native(
                    reference_audio, opts.s3gen_gguf_path,
                    /*max_cond_tokens=*/ builtin_cond_len,
                    prompt_token_from_ref, cond_tokens,
                    n_threads, /*backend=*/ model.backend, opts.verbose)) {
                v.cond_tokens = std::move(cond_tokens);
            }
        }

        if (v.prompt_feat.empty()) {
            int rows = 0;
            if (!compute_prompt_feat_native(
                    reference_audio, opts.s3gen_gguf_path,
                    v.prompt_feat, rows, opts.verbose)) {
                throw std::runtime_error(
                    "Engine: failed to compute prompt_feat from reference_audio");
            }
            v.prompt_feat_rows = rows;
        }
        if (v.embedding.empty()) {
            if (!compute_embedding_native(
                    reference_audio, opts.s3gen_gguf_path,
                    v.embedding,
                    /*backend=*/ model.backend, opts.verbose)) {
                // CAMPPlus tensors predate Phase 2d-a in this GGUF.
                // `compute_embedding_native` already logged the concrete
                // error to stderr; callers that want a hard failure can
                // re-run after re-exporting the S3Gen GGUF with a
                // current scripts/convert-s3gen-to-gguf.py.
                fprintf(stderr,
                        "Engine: voice-cloning embedding unavailable; "
                        "falling back to built-in speaker embedding for %s\n",
                        reference_audio.c_str());
            }
        }
        if (v.prompt_token.empty() && !prompt_token_from_ref.empty()) {
            v.prompt_token = std::move(prompt_token_from_ref);
        }
    }

    void free_cond_override() {
        if (model.buffer_override) { ggml_backend_buffer_free(model.buffer_override); model.buffer_override = nullptr; }
        if (model.ctx_override)    { ggml_free(model.ctx_override);                   model.ctx_override    = nullptr; }
    }

    // Undo any installed voice: T3 tensors back to the GGUF's values, no
    // S3Gen overrides.
    void restore_builtin_voice() {
        free_cond_override();
        model.builtin_cond_prompt_tokens = builtin_ct_tensor;
        model.hparams.cond_prompt_len    = builtin_cond_len;
        ggml_backend_tensor_set(model.builtin_speaker_emb, builtin_se.data(), 0,
                                ggml_nbytes(model.builtin_speaker_emb));
        ggml_backend_tensor_set(builtin_ct_tensor, builtin_ct.data(), 0,
                                ggml_nbytes(builtin_ct_tensor));
        s3gen_prompt_feat.clear();
        s3gen_prompt_feat_rows = 0;
        s3gen_embedding.clear();
        s3gen_prompt_token.clear();
        voice_overridden = false;
    }

    // Writes `v` into model.builtin_speaker_emb / builtin_cond_prompt_tokens
    // so the next T3 graphs pick it up, and stashes the three S3Gen-side
    // tensors for synthesize().  Validates before touching anything.
    void install_voice(VoiceData && v) {
        if (!v.speaker_emb.empty() &&
            (int64_t) v.speaker_emb.size() != ggml_nelements(model.builtin_speaker_emb)) {
            throw std::runtime_error(
                "Engine: speaker_emb size mismatch with builtin tensor");
        }
        restore_builtin_voice();

        if (!v.speaker_emb.empty()) {
            ggml_backend_tensor_set(
                model.builtin_speaker_emb, v.speaker_emb.data(), 0,
                ggml_nbytes(model.builtin_speaker_emb));
            voice_overridden = true;
        }

        if (!v.cond_tokens.empty()) {
            if ((int64_t) v.cond_tokens.size() == ggml_nelements(builtin_ct_tensor)) {
                ggml_backend_tensor_set(
                    builtin_ct_tensor, v.cond_tokens.data(), 0,
                    ggml_nbytes(builtin_ct_tensor));
            } else {
                ggml_init_params op = { ggml_tensor_overhead() * 2, nullptr, true };
                model.ctx_override = ggml_init(op);
                if (!model.ctx_override) {
                    throw std::runtime_error("Engine: ggml_init(ctx_override) failed");
                }
                ggml_tensor * new_ct = ggml_new_tensor_1d(
                    model.ctx_override, GGML_TYPE_I32, (int64_t) v.cond_tokens.size());
                ggml_set_name(new_ct,
                              "chatterbox/builtin/cond_prompt_speech_tokens_override");
                model.buffer_override = ggml_backend_alloc_ctx_tensors(
                    model.ctx_override, model.backend);
                if (!model.buffer_override) {
                    free_cond_override();
                    throw std::runtime_error("Engine: alloc override buffer failed");
                }
                ggml_backend_tensor_set(
                    new_ct, v.cond_tokens.data(), 0, v.cond_tokens.size() * sizeof(int32_t));
                model.builtin_cond_prompt_tokens = new_ct;
                model.hparams.cond_prompt_len = (int32_t) v.cond_tokens.size();
            }
            voice_overridden = true;
        }

        s3gen_prompt_feat      = std::move(v.prompt_feat);
        s3gen_prompt_feat_rows = v.prompt_feat_rows;
        s3gen_embedding        = std::move(v.embedding);
        s3gen_prompt_token     = std::move(v.prompt_token);
    }

    // The voice named by the options: voice_dir first, reference_audio for
    // whatever it lacks.
    void bake_voice_conditioning() {
        if (opts.reference_audio.empty() && opts.voice_dir.empty()) {
            return;
        }
        VoiceData v;
        if (!opts.voice_dir.empty()) v = load_voice_dir(opts.voice_dir);
        if (!opts.reference_audio.empty()) compute_voice(opts.reference_audio, v);
        install_voice(std::move(v));
    }

    void set_voice_dir(const std::string & dir) {
        if (!std::filesystem::is_directory(dir)) {
            throw std::runtime_error("Engine: voice_dir not found: " + dir);
        }
        VoiceData v = load_voice_dir(dir);
        if (v.speaker_emb.empty() || v.cond_tokens.empty()) {
            throw std::runtime_error(
                "Engine: voice_dir lacks speaker_emb.npy or "
                "cond_prompt_speech_tokens.npy: " + dir);
        }
        install_voice(std::move(v));
    }

    void set_voice_file(const std::string & path) {
        VoiceData v = read_voice_file(path);
        if (v.speaker_emb.empty() || v.cond_tokens.empty()) {
            throw std::runtime_error("Engine: voice file lacks the T3 conditioning: " + path);
        }
        install_voice(std::move(v));
    }

    void save_voice_file(const std::string & reference_audio, const std::string & path) {
        write_voice_file(path, voice_of(reference_audio));
    }

    // The complete profile of a reference recording, computed with the
    // loaded models; the engine's current voice is not touched.
    VoiceData voice_of(const std::string & reference_audio) {
        if (!std::filesystem::exists(reference_audio)) {
            throw std::runtime_error("Engine: reference_audio not found: " + reference_audio);
        }
        if (!validate_reference_audio(reference_audio)) {
            throw std::runtime_error("Engine: reference_audio failed validation: " + reference_audio);
        }
        wait_for_preload(s3gen_preload_thread);
        VoiceData v;
        compute_voice(reference_audio, v);
        if (v.speaker_emb.empty() || v.cond_tokens.empty()) {
            throw std::runtime_error(
                "Engine: the GGUFs lack the voice encoders needed to bake a voice");
        }
        return v;
    }

    void save_voice(const std::string & reference_audio, const std::string & dir) {
        const VoiceData v = voice_of(reference_audio);
        std::filesystem::create_directories(dir);
        npy_save_f32(dir + "/speaker_emb.npy",
                     {(int64_t) v.speaker_emb.size()}, v.speaker_emb.data());
        npy_save_i32(dir + "/cond_prompt_speech_tokens.npy",
                     {(int64_t) v.cond_tokens.size()}, v.cond_tokens.data());
        if (!v.embedding.empty()) {
            npy_save_f32(dir + "/embedding.npy",
                         {(int64_t) v.embedding.size()}, v.embedding.data());
        }
        if (!v.prompt_token.empty()) {
            npy_save_i32(dir + "/prompt_token.npy",
                         {(int64_t) v.prompt_token.size()}, v.prompt_token.data());
        }
        if (!v.prompt_feat.empty() && v.prompt_feat_rows > 0) {
            npy_save_f32(dir + "/prompt_feat.npy",
                         {(int64_t) v.prompt_feat_rows, 80}, v.prompt_feat.data());
        }
    }

    // EngineOptions with the per-call overrides applied.
    EngineOptions resolved(const SynthesisParams & p) const {
        EngineOptions o = opts;
        if (!p.language.empty())     o.language       = p.language;
        if (p.seed >= 0)             o.seed           = p.seed;
        if (p.temperature >= 0.0f)   o.temperature    = p.temperature;
        if (p.top_p >= 0.0f)         o.top_p          = p.top_p;
        if (p.repeat_penalty >= 0.0f) o.repeat_penalty = p.repeat_penalty;
        if (p.cfg_weight >= 0.0f)    o.cfg_weight     = p.cfg_weight;
        if (p.min_p >= 0.0f)         o.min_p          = p.min_p;
        if (p.exaggeration >= 0.0f)  o.exaggeration   = p.exaggeration;
        if (p.cfm_steps >= 0)        o.cfm_steps      = p.cfm_steps;
        return o;
    }

    // Multilingual T3: classifier-free guidance over a cond/uncond pair,
    // as the CLI's decode loop does.
    std::vector<int32_t> run_t3_mtl(const std::string & text, const EngineOptions & o) {
        if (o.language.empty()) {
            throw std::runtime_error("Engine: a language is required for the multilingual model");
        }
        if (!mtl_tok.is_language_supported(o.language)) {
            throw std::runtime_error("Engine: unsupported language: " + o.language);
        }
        // Python ChatterboxMultilingualTTS.generate pads with
        // start_text_token + ids + stop_text_token.
        const std::vector<int32_t> ids = mtl_tok.encode(text, o.language);
        if (ids.empty()) {
            throw std::runtime_error("Engine: text tokenised to empty sequence");
        }
        std::vector<int32_t> text_tokens;
        text_tokens.reserve(ids.size() + 2);
        text_tokens.push_back(model.hparams.start_text_token);
        text_tokens.insert(text_tokens.end(), ids.begin(), ids.end());
        text_tokens.push_back(model.hparams.stop_text_token);

        chatterbox_sampling_params sp;
        sp.top_k          = o.top_k;
        sp.top_p          = o.top_p;
        sp.temp           = o.temperature;
        sp.repeat_penalty = o.repeat_penalty;
        sp.min_p          = o.min_p;
        sp.cfg_weight     = o.cfg_weight;

        const int n_threads = resolve_thread_count(o.n_threads);
        std::mt19937 rng(o.seed);

        std::vector<float> logits_c, logits_u;
        int prompt_len = 0;
        mtl_align_probe probe;
        mtl_alignment_analyzer analyzer((int) text_tokens.size());
        if (!eval_prompt_mtl(model, allocr, n_threads, text_tokens, o.exaggeration,
                             logits_c, logits_u, prompt_len, &probe)) {
            throw std::runtime_error("Engine: T3 prompt eval failed");
        }

        const int32_t stop = model.hparams.stop_speech_token;
        int n_past = prompt_len;
        std::vector<int32_t> generated;
        generated.reserve((size_t) o.n_predict + 1);

        // The alignment decides about the stop token before each sample:
        // never while the text is not read to its end, at once when the
        // speech goes on past it.
        auto sample = [&]() -> int32_t {
            switch (analyzer.step(probe)) {
                case mtl_alignment_analyzer::FORCE_STOP:
                    return stop;
                case mtl_alignment_analyzer::SUPPRESS_STOP:
                    if (stop >= 0 && (size_t) stop < logits_c.size()) {
                        logits_c[stop] = -32768.0f;
                        logits_u[stop] = -32768.0f;
                    }
                    break;
                case mtl_alignment_analyzer::KEEP:
                    break;
            }
            return sample_next_token_mtl(logits_c, logits_u, generated, sp, rng, stop);
        };

        int32_t current = sample();
        generated.push_back(current);

        for (int i = 0; i < o.n_predict; ++i) {
            if (cancel_flag.load(std::memory_order_relaxed)) {
                throw std::runtime_error("Engine: synthesis cancelled during T3 decode");
            }
            if (current == stop) break;
            if (n_past + 1 > model.hparams.n_ctx) break;
            if (!eval_step_mtl(model, allocr, n_threads, n_past, current, logits_c, logits_u,
                               &probe)) {
                throw std::runtime_error("Engine: T3 step eval failed");
            }
            ++n_past;
            current = sample();
            generated.push_back(current);

            // Three identical tokens in a row are the multilingual model's
            // end-of-speech cadence (the Python AlignmentStreamAnalyzer's
            // token_repetition check); what follows is hallucinated.
            const size_t n = generated.size();
            if (n >= 3 && generated[n - 1] == generated[n - 2] &&
                generated[n - 2] == generated[n - 3]) {
                break;
            }
        }

        if (!generated.empty() && generated.back() == stop) generated.pop_back();
        return generated;
    }

    std::vector<int32_t> run_t3(const std::string & text, const EngineOptions & o) {
        if (is_mtl) return run_t3_mtl(text, o);
        if (model.tok_tokens.empty()) {
            throw std::runtime_error(
                "Engine: T3 GGUF has no embedded tokenizer; "
                "re-run scripts/convert-t3-turbo-to-gguf.py");
        }

        gpt2_bpe bpe;
        bpe.load_from_arrays(model.tok_tokens, model.tok_merges);
        const std::string normalised = gpt2_bpe::punc_norm(text);
        const std::vector<int32_t> text_tokens = bpe.tokenize(normalised);
        if (text_tokens.empty()) {
            throw std::runtime_error("Engine: text tokenised to empty sequence");
        }

        chatterbox_sampling_params sp;
        sp.top_k          = o.top_k;
        sp.top_p          = o.top_p;
        sp.temp           = o.temperature;
        sp.repeat_penalty = o.repeat_penalty;

        const int n_threads = resolve_thread_count(o.n_threads);
        std::mt19937 rng(o.seed);

        std::vector<float> logits;
        int prompt_len = 0;
        if (!eval_prompt(model, allocr, n_threads, text_tokens, logits, prompt_len)) {
            throw std::runtime_error("Engine: T3 prompt eval failed");
        }

        int n_past = prompt_len;
        std::vector<int32_t> generated;
        generated.reserve((size_t) o.n_predict + 1);

        int32_t current = sample_next_token_ex(logits, generated, sp, rng);
        generated.push_back(current);

        for (int i = 0; i < o.n_predict; ++i) {
            if (cancel_flag.load(std::memory_order_relaxed)) {
                throw std::runtime_error("Engine: synthesis cancelled during T3 decode");
            }
            if (current == model.hparams.stop_speech_token) break;
            if (n_past + 1 > model.hparams.n_ctx) break;
            if (!eval_step(model, allocr, n_threads, n_past, current, logits)) {
                throw std::runtime_error("Engine: T3 step eval failed");
            }
            ++n_past;
            current = sample_next_token_ex(logits, generated, sp, rng);
            generated.push_back(current);
        }

        if (!generated.empty() && generated.back() == model.hparams.stop_speech_token) {
            generated.pop_back();
        }
        return generated;
    }

    // Populate the fixed fields of s3gen_synthesize_opts (paths, threads,
    // seed, voice overrides, backend hints).  Streaming-specific fields
    // (finalize, hift_cache_source, skip_mel_frames, ...) are set per
    // chunk by `synthesize_streaming` below.
    void fill_common_s3gen_opts(s3gen_synthesize_opts & sopts, const EngineOptions & o) {
        sopts.s3gen_gguf_path = opts.s3gen_gguf_path;
        sopts.out_wav_path    = "";
        sopts.seed            = o.seed;
        sopts.n_threads       = resolve_thread_count(opts.n_threads);
        sopts.verbose         = opts.verbose;
        sopts.n_gpu_layers    = opts.n_gpu_layers;

        if (!s3gen_prompt_feat.empty()) {
            sopts.prompt_feat_override      = s3gen_prompt_feat;
            sopts.prompt_feat_rows_override = s3gen_prompt_feat_rows;
        }
        if (!s3gen_embedding.empty()) {
            sopts.embedding_override = s3gen_embedding;
        }
        if (!s3gen_prompt_token.empty()) {
            sopts.prompt_token_override = s3gen_prompt_token;
        }
    }

    SynthesisResult synthesize_batch(const std::vector<int32_t> & speech_tokens,
                                     const EngineOptions & o,
                                     SynthesisResult && partial) {
        s3gen_synthesize_opts sopts;
        fill_common_s3gen_opts(sopts, o);
        sopts.cfm_steps = o.cfm_steps;

        SynthesisResult result = std::move(partial);
        sopts.pcm_out = &result.pcm;

        const auto s3_t0 = std::chrono::steady_clock::now();
        const int rc = s3gen_synthesize_to_wav(speech_tokens, sopts);
        const auto s3_t1 = std::chrono::steady_clock::now();
        if (rc != 0) {
            throw std::runtime_error("Engine: s3gen_synthesize_to_wav failed with code "
                                     + std::to_string(rc));
        }

        result.sample_rate   = 24000;
        result.t3_tokens     = (int) speech_tokens.size();
        result.audio_samples = (int) result.pcm.size();
        result.s3gen_ms      = std::chrono::duration<double, std::milli>(s3_t1 - s3_t0).count();
        return result;
    }

    // Ports main.cpp's --stream-chunk-tokens loop.  Splits speech_tokens
    // into chunks of stream_chunk_tokens (with an optional smaller first
    // chunk), carries `hift_cache_source` and `skip_mel_frames` across
    // chunks for phase-continuous seams, and invokes `on_chunk` with
    // each chunk's PCM as it's produced.  Accumulates the full PCM in
    // the returned SynthesisResult so batch callers get the same shape.
    SynthesisResult synthesize_streaming(
        const std::vector<int32_t> & speech_tokens,
        const StreamCallback & on_chunk,
        const EngineOptions & o,
        SynthesisResult && partial) {

        std::vector<int32_t> seg_toks = speech_tokens;
        for (int i = 0; i < kS3GenLookaheadTokens; ++i) {
            seg_toks.push_back(kS3GenSilenceToken);
        }
        const int total_n = (int) seg_toks.size();

        const int chunk_n       = opts.stream_chunk_tokens;
        const int first_chunk_n = opts.stream_first_chunk_tokens > 0
                                    ? opts.stream_first_chunk_tokens
                                    : chunk_n;

        std::vector<int> boundaries = {0};
        int cursor = std::min(first_chunk_n, total_n);
        boundaries.push_back(cursor);
        while (cursor < total_n) {
            cursor = std::min(cursor + chunk_n, total_n);
            boundaries.push_back(cursor);
        }
        // Absorb a tiny trailing chunk into the previous one (avoids
        // paying the full encoder+CFM cost for a handful of new tokens;
        // matches main.cpp's tail-merge heuristic).
        const int min_tail = std::max(6, chunk_n / 3);
        if (boundaries.size() >= 3) {
            const int tail_len = boundaries.back() - boundaries[boundaries.size() - 2];
            if (tail_len < min_tail) boundaries.erase(boundaries.end() - 2);
        }

        std::vector<float> hift_cache_source;
        int prev_mels_emitted = 0;

        SynthesisResult result = std::move(partial);
        result.pcm.clear();

        const int n_chunks = (int) boundaries.size() - 1;
        double s3gen_ms_total = 0.0;

        for (int k = 1; k <= n_chunks; ++k) {
            if (cancel_flag.load(std::memory_order_relaxed)) {
                throw std::runtime_error("Engine: synthesis cancelled during streaming");
            }
            const int end              = boundaries[k];
            const bool is_last_in_seg  = (end == total_n);
            std::vector<int32_t> toks(seg_toks.begin(), seg_toks.begin() + end);

            s3gen_synthesize_opts copts;
            fill_common_s3gen_opts(copts, o);
            std::vector<float> chunk_pcm;
            copts.pcm_out                   = &chunk_pcm;
            copts.append_lookahead_silence  = false;
            copts.finalize                  = is_last_in_seg;
            copts.skip_mel_frames           = prev_mels_emitted;
            copts.apply_trim_fade           = (k == 1);
            copts.hift_cache_source         = hift_cache_source;
            std::vector<float> tail_out;
            copts.hift_source_tail_out      = &tail_out;
            copts.source_tail_samples       = 480;
            copts.cfm_steps                 = opts.stream_cfm_steps;

            const auto s3_t0 = std::chrono::steady_clock::now();
            const int rc = s3gen_synthesize_to_wav(toks, copts);
            const auto s3_t1 = std::chrono::steady_clock::now();
            if (rc != 0) {
                throw std::runtime_error(
                    "Engine: streaming chunk " + std::to_string(k) +
                    " failed with code " + std::to_string(rc));
            }
            s3gen_ms_total += std::chrono::duration<double, std::milli>(s3_t1 - s3_t0).count();

            on_chunk(chunk_pcm.data(), chunk_pcm.size(), k - 1, is_last_in_seg);

            result.pcm.insert(result.pcm.end(), chunk_pcm.begin(), chunk_pcm.end());
            hift_cache_source = std::move(tail_out);
            const size_t chunk_samples = chunk_pcm.size();
            prev_mels_emitted += (int)(chunk_samples / 480);
        }

        result.sample_rate   = 24000;
        result.t3_tokens     = (int) speech_tokens.size();
        result.audio_samples = (int) result.pcm.size();
        result.s3gen_ms      = s3gen_ms_total;
        return result;
    }

    SynthesisResult synthesize(const std::string & text,
                               const StreamCallback & on_chunk,
                               const SynthesisParams & params) {
        if (text.empty()) {
            throw std::runtime_error("Engine: text is empty");
        }
        cancel_flag.store(false, std::memory_order_relaxed);
        const EngineOptions o = resolved(params);

        const auto t3_t0 = std::chrono::steady_clock::now();
        std::vector<int32_t> speech_tokens = run_t3(text, o);
        const auto t3_t1 = std::chrono::steady_clock::now();
        if (speech_tokens.empty()) {
            throw std::runtime_error("Engine: T3 produced no speech tokens");
        }

        wait_for_preload(s3gen_preload_thread);

        SynthesisResult partial;
        partial.t3_ms = std::chrono::duration<double, std::milli>(t3_t1 - t3_t0).count();

        const bool use_streaming = on_chunk && opts.stream_chunk_tokens > 0;
        return use_streaming
            ? synthesize_streaming(speech_tokens, on_chunk, o, std::move(partial))
            : synthesize_batch(speech_tokens, o, std::move(partial));
    }
};

Engine::Engine(const EngineOptions & opts)
    : pimpl_(std::make_unique<Impl>(opts)) {}

Engine::~Engine() = default;
Engine::Engine(Engine &&) noexcept            = default;
Engine & Engine::operator=(Engine &&) noexcept = default;

SynthesisResult Engine::synthesize(const std::string & text) {
    return pimpl_->synthesize(text, StreamCallback{}, SynthesisParams{});
}

SynthesisResult Engine::synthesize(const std::string & text,
                                   const StreamCallback & on_chunk) {
    return pimpl_->synthesize(text, on_chunk, SynthesisParams{});
}

SynthesisResult Engine::synthesize(const std::string & text,
                                   const SynthesisParams & params) {
    return pimpl_->synthesize(text, StreamCallback{}, params);
}

void Engine::set_voice_dir(const std::string & voice_dir) {
    pimpl_->set_voice_dir(voice_dir);
}

void Engine::set_voice_file(const std::string & voice_file) {
    pimpl_->set_voice_file(voice_file);
}

void Engine::save_voice_file(const std::string & reference_audio,
                             const std::string & voice_file) {
    pimpl_->save_voice_file(reference_audio, voice_file);
}

void Engine::use_builtin_voice() {
    pimpl_->restore_builtin_voice();
}

void Engine::save_voice(const std::string & reference_audio,
                        const std::string & voice_dir) {
    pimpl_->save_voice(reference_audio, voice_dir);
}

bool Engine::is_multilingual() const {
    return pimpl_->is_mtl;
}

std::vector<std::string> Engine::languages() const {
    if (!pimpl_->is_mtl) return {};
    std::vector<std::string> out;
    for (const auto & l : mtl_tokenizer::supported_languages()) {
        if (pimpl_->mtl_tok.is_language_supported(l)) out.push_back(l);
    }
    return out;
}

void Engine::cancel() {
    if (pimpl_) pimpl_->cancel_flag.store(true, std::memory_order_relaxed);
}

const EngineOptions & Engine::options() const {
    return pimpl_->opts;
}

} // namespace tts_cpp::chatterbox
