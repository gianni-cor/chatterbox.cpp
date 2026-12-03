// chatterbox-server: the Chatterbox engine kept resident behind a small HTTP
// API, so a host application pays the model load once instead of at every
// sentence.
//
//   chatterbox-server --model T3.gguf --s3gen-gguf S3GEN.gguf
//                     [--host 127.0.0.1] [--port 8080] [--gpu | --cpu]
//                     [--threads N] [--language CODE] [--verbose]
//
// Access: when the environment variable CHATTERBOX_ACCESS_TOKEN is set,
// every request must carry `Authorization: Bearer <token>`.  The token is
// read from the environment rather than a flag so it does not show in the
// process list.
//
// Endpoints (JSON in, JSON out unless stated):
//
//   GET  /v1/health        {"status":"ok"}; answers once the models are loaded
//   GET  /v1/capabilities  variant, languages, sample rate, defaults
//   POST /v1/voices        {"reference_audio": PATH, and "voice_file": PATH
//                          or "voice_dir": PATH}
//                          bakes the voice profile of a mono wav (>= 5 s)
//                          into one file, or into a directory (the
//                          `tts-cli --save-voice` layout)
//   POST /v1/generate      {"text": "...", "language": "en",
//                           "voice_file" or "voice_dir": PATH (optional;
//                           the built-in voice without either),
//                           "seed", "temperature", "top_p",
//                           "repeat_penalty", "cfg_weight", "min_p",
//                           "exaggeration", "cfm_steps"}
//                          -> audio/wav (16-bit mono, 24 kHz), with the
//                          timings in X-Audio-Ms / X-T3-Ms / X-S3Gen-Ms
//   POST /v1/cancel        {} -> {"cancelled": bool}; stops the generation in
//                          progress while it decodes speech tokens (the
//                          vocoder stage that follows is not interruptible)
//
// A POST needs a body (an empty object will do): one without a
// Content-Length is refused with 400.
//
// Errors are {"detail": "..."} with 400 (bad request), 401 (token), 409
// (cancelled) or 500.
//
// One generation runs at a time (the engine is not re-entrant); other
// requests wait their turn.  Paths are local paths on the machine the
// server runs on: bind it to loopback.

#include "httplib.h"
#include "json.hpp"

#include "tts-cpp/chatterbox/engine.h"

#ifdef _WIN32
#include <clocale>
#include <shellapi.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
using tts_cpp::chatterbox::Engine;
using tts_cpp::chatterbox::EngineOptions;
using tts_cpp::chatterbox::SynthesisParams;
using tts_cpp::chatterbox::SynthesisResult;

namespace {

struct server_params {
    std::string model;
    std::string s3gen;
    std::string host = "127.0.0.1";
    int         port = 8080;
    int         n_gpu_layers = 0;
    int         n_threads = 0;
    std::string language;
    bool        verbose = false;
};

void usage(const char * argv0) {
    fprintf(stderr,
        "usage: %s --model T3.gguf --s3gen-gguf S3GEN.gguf [options]\n"
        "  --host HOST          address to bind (default: 127.0.0.1)\n"
        "  --port N             port to bind; 0 picks a free one (default: 8080)\n"
        "  --gpu                run on the GPU backend this build has (CPU if none works)\n"
        "  --cpu                run on the CPU (default)\n"
        "  --n-gpu-layers N     same as --gpu when N > 0\n"
        "  --threads N          CPU threads (default: up to 4)\n"
        "  --language CODE      default language for the multilingual model\n"
        "  --verbose            per-stage timings on stderr\n"
        "environment:\n"
        "  CHATTERBOX_ACCESS_TOKEN   when set, requests need Authorization: Bearer <token>\n",
        argv0);
}

bool parse_args(int argc, char ** argv, server_params & p) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: %s needs a value\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        auto next_int = [&](const char * flag, int & out) -> bool {
            const char * v = next(flag);
            if (!v) return false;
            char * end = nullptr;
            const long n = std::strtol(v, &end, 10);
            if (end == v || *end != '\0') {
                fprintf(stderr, "error: %s needs an integer, got '%s'\n", flag, v);
                return false;
            }
            out = (int) n;
            return true;
        };
        if (a == "--model")             { auto v = next("--model");      if (!v) return false; p.model = v; }
        else if (a == "--s3gen-gguf")   { auto v = next("--s3gen-gguf"); if (!v) return false; p.s3gen = v; }
        else if (a == "--host")         { auto v = next("--host");       if (!v) return false; p.host = v; }
        else if (a == "--port")         { if (!next_int("--port", p.port)) return false; }
        else if (a == "--gpu")          { p.n_gpu_layers = 99; }
        else if (a == "--cpu")          { p.n_gpu_layers = 0; }
        else if (a == "--n-gpu-layers") { if (!next_int("--n-gpu-layers", p.n_gpu_layers)) return false; }
        else if (a == "--threads")      { if (!next_int("--threads", p.n_threads)) return false; }
        else if (a == "--language")     { auto v = next("--language");   if (!v) return false; p.language = v; }
        else if (a == "--verbose")      { p.verbose = true; }
        else if (a == "--help" || a == "-h") { usage(argv[0]); std::exit(0); }
        else {
            fprintf(stderr, "error: unknown argument '%s'\n", a.c_str());
            return false;
        }
    }
    if (p.model.empty() || p.s3gen.empty()) {
        fprintf(stderr, "error: --model and --s3gen-gguf are required\n");
        return false;
    }
    if (p.port < 0 || p.port > 65535) {
        fprintf(stderr, "error: --port must be between 0 and 65535\n");
        return false;
    }
    return true;
}

// A request the caller got wrong (as opposed to a failure of ours).
struct bad_request : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Compares in time that depends only on the lengths, so the token cannot
// be guessed one character at a time from response times.
bool same_token(const std::string & a, const std::string & b) {
    unsigned char diff = (unsigned char) (a.size() != b.size());
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i) diff |= (unsigned char) (a[i] ^ b[i]);
    return diff == 0;
}

std::string wav_bytes(const std::vector<float> & pcm, int sample_rate) {
    const uint32_t n         = (uint32_t) pcm.size();
    const uint32_t data_size = n * 2;
    std::string out;
    out.reserve(44 + data_size);
    auto u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) out.push_back((char) ((v >> (8 * i)) & 0xFF)); };
    auto u16 = [&](uint16_t v) { for (int i = 0; i < 2; ++i) out.push_back((char) ((v >> (8 * i)) & 0xFF)); };
    out += "RIFF"; u32(36 + data_size); out += "WAVE";
    out += "fmt "; u32(16); u16(1); u16(1);
    u32((uint32_t) sample_rate); u32((uint32_t) sample_rate * 2); u16(2); u16(16);
    out += "data"; u32(data_size);
    for (float s : pcm) {
        const float c = s < -1.0f ? -1.0f : (s > 1.0f ? 1.0f : s);
        u16((uint16_t) (int16_t) (c * 32767.0f));
    }
    return out;
}

void send_error(httplib::Response & res, int status, const std::string & detail) {
    res.status = status;
    res.set_content(json{{"detail", detail}}.dump(), "application/json");
}

json parse_body(const httplib::Request & req) {
    json body = json::parse(req.body, nullptr, /*allow_exceptions=*/ false);
    if (body.is_discarded() || !body.is_object()) {
        throw bad_request("the body must be a JSON object");
    }
    return body;
}

std::string str_field(const json & body, const char * key, bool required) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) {
        if (required) throw bad_request(std::string("missing field: ") + key);
        return {};
    }
    if (!it->is_string()) throw bad_request(std::string("field must be a string: ") + key);
    return it->get<std::string>();
}

bool num_field(const json & body, const char * key, double lo, double hi, double & out) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) return false;
    if (!it->is_number()) throw bad_request(std::string("field must be a number: ") + key);
    out = it->get<double>();
    if (!(out >= lo && out <= hi)) {
        throw bad_request(std::string("field out of range: ") + key);
    }
    return true;
}

// Identifies the profile in a voice directory well enough to notice that
// A voice named by a request: one file, or a directory of .npy files.
struct voice_ref {
    std::string path;
    bool        is_file = false;
    bool empty() const { return path.empty(); }
};

voice_ref voice_field(const json & body) {
    const std::string file = str_field(body, "voice_file", false);
    const std::string dir  = str_field(body, "voice_dir", false);
    if (!file.empty() && !dir.empty()) {
        throw bad_request("give voice_file or voice_dir, not both");
    }
    return file.empty() ? voice_ref{dir, false} : voice_ref{file, true};
}

// Identifies a profile well enough to notice that it was rewritten in
// place (a voice cloned again under the same path).
std::string voice_stamp(const voice_ref & v) {
    if (v.empty()) return "";
    std::error_code ec;
    const std::string probe = v.is_file ? v.path : v.path + "/speaker_emb.npy";
    const auto t = std::filesystem::last_write_time(probe, ec);
    if (ec) return v.path;
    return v.path + "@" + std::to_string((long long) t.time_since_epoch().count());
}

} // namespace

#ifdef _WIN32
// Paths arrive as UTF-8 in requests, and the command line may hold names
// outside the ANSI code page: take the arguments from the wide command
// line as UTF-8 and make the C runtime (fopen, fstream, std::filesystem)
// read narrow paths as UTF-8 too.
std::vector<std::string> utf8_args() {
    std::vector<std::string> out;
    int n = 0;
    wchar_t ** wargv = CommandLineToArgvW(GetCommandLineW(), &n);
    if (!wargv) return out;
    for (int i = 0; i < n; ++i) {
        const int len = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
        std::string a(len > 0 ? (size_t) len - 1 : 0, ' ');
        if (len > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, a.data(), len, nullptr, nullptr);
        out.push_back(std::move(a));
    }
    LocalFree(wargv);
    return out;
}
#endif

int main(int argc, char ** argv) {
#ifdef _WIN32
    std::setlocale(LC_ALL, ".UTF-8");
    // Numbers in JSON and logs keep the C format.
    std::setlocale(LC_NUMERIC, "C");
    std::vector<std::string> args = utf8_args();
    std::vector<char *> arg_ptrs;
    for (auto & a : args) arg_ptrs.push_back(a.data());
    if (!arg_ptrs.empty()) {
        argc = (int) arg_ptrs.size();
        argv = arg_ptrs.data();
    }
#endif
    server_params params;
    if (!parse_args(argc, argv, params)) {
        usage(argv[0]);
        return 2;
    }

    const char * token_env = std::getenv("CHATTERBOX_ACCESS_TOKEN");
    const std::string token = token_env ? token_env : "";

    EngineOptions opts;
    opts.t3_gguf_path    = params.model;
    opts.s3gen_gguf_path = params.s3gen;
    opts.n_gpu_layers    = params.n_gpu_layers;
    opts.n_threads       = params.n_threads;
    opts.language        = params.language;
    opts.verbose         = params.verbose;

    std::unique_ptr<Engine> engine;
    const auto load_t0 = std::chrono::steady_clock::now();
    try {
        engine = std::make_unique<Engine>(opts);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - load_t0).count();
    const std::vector<std::string> languages = engine->languages();

    // Serialises everything that touches the engine but cancel().
    std::mutex  engine_mutex;
    std::string installed_voice;   // voice_stamp of the installed profile; empty = built-in
    std::atomic<bool> generating{false};

    httplib::Server server;
    server.set_payload_max_length(1024 * 1024);

    server.set_pre_routing_handler([&](const httplib::Request & req, httplib::Response & res) {
        if (token.empty()) return httplib::Server::HandlerResponse::Unhandled;
        const std::string auth = req.get_header_value("Authorization");
        const std::string prefix = "Bearer ";
        if (auth.compare(0, prefix.size(), prefix) == 0 &&
            same_token(auth.substr(prefix.size()), token)) {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        send_error(res, 401, "missing or wrong access token");
        return httplib::Server::HandlerResponse::Handled;
    });

    // Turns the exceptions of a handler into the documented error shapes.
    auto guarded = [](auto handler) {
        return [handler](const httplib::Request & req, httplib::Response & res) {
            try {
                handler(req, res);
            } catch (const bad_request & e) {
                send_error(res, 400, e.what());
            } catch (const std::exception & e) {
                send_error(res, 500, e.what());
            }
        };
    };

    server.Get("/v1/health", [](const httplib::Request &, httplib::Response & res) {
        res.set_content(json{{"status", "ok"}}.dump(), "application/json");
    });

    server.Get("/v1/capabilities", [&](const httplib::Request &, httplib::Response & res) {
        const EngineOptions & o = engine->options();
        json body = {
            {"variant", engine->is_multilingual() ? "t3_mtl" : "t3_turbo"},
            {"languages", languages},
            {"sample_rate", 24000},
            {"gpu", o.n_gpu_layers > 0},
            {"load_ms", load_ms},
            {"defaults", {
                {"language", o.language},
                {"seed", o.seed},
                {"temperature", o.temperature},
                {"top_p", o.top_p},
                {"repeat_penalty", o.repeat_penalty},
                {"cfg_weight", o.cfg_weight},
                {"min_p", o.min_p},
                {"exaggeration", o.exaggeration},
                {"cfm_steps", o.cfm_steps},
            }},
        };
        res.set_content(body.dump(), "application/json");
    });

    server.Post("/v1/voices", guarded([&](const httplib::Request & req, httplib::Response & res) {
        const json body = parse_body(req);
        const std::string reference = str_field(body, "reference_audio", true);
        const voice_ref voice = voice_field(body);
        if (voice.empty()) throw bad_request("missing field: voice_file or voice_dir");
        if (!std::filesystem::exists(reference)) {
            throw bad_request("reference_audio not found");
        }

        std::lock_guard<std::mutex> lock(engine_mutex);
        const auto t0 = std::chrono::steady_clock::now();
        if (voice.is_file) engine->save_voice_file(reference, voice.path);
        else               engine->save_voice(reference, voice.path);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        // The profile at this path may be the installed one, now stale.
        installed_voice = installed_voice.empty() ? "" : "?";
        res.set_content(json{{voice.is_file ? "voice_file" : "voice_dir", voice.path}, {"ms", ms}}.dump(),
                        "application/json");
    }));

    server.Post("/v1/generate", guarded([&](const httplib::Request & req, httplib::Response & res) {
        const json body = parse_body(req);
        const std::string text = str_field(body, "text", true);
        if (text.empty()) throw bad_request("text is empty");
        const voice_ref voice = voice_field(body);

        SynthesisParams sp;
        sp.language = str_field(body, "language", false);
        if (engine->is_multilingual()) {
            const std::string lang = sp.language.empty() ? engine->options().language : sp.language;
            if (lang.empty()) throw bad_request("missing field: language");
            bool known = false;
            for (const auto & l : languages) known = known || (l == lang);
            if (!known) throw bad_request("unsupported language: " + lang);
        }
        double v = 0.0;
        if (num_field(body, "seed", 0, 2147483647.0, v))    sp.seed           = (int) v;
        if (num_field(body, "temperature", 0.01, 5.0, v))   sp.temperature    = (float) v;
        if (num_field(body, "top_p", 0.0, 1.0, v))          sp.top_p          = (float) v;
        if (num_field(body, "repeat_penalty", 1.0, 10.0, v)) sp.repeat_penalty = (float) v;
        if (num_field(body, "cfg_weight", 0.0, 5.0, v))     sp.cfg_weight     = (float) v;
        if (num_field(body, "min_p", 0.0, 1.0, v))          sp.min_p          = (float) v;
        if (num_field(body, "exaggeration", 0.0, 1.0, v))   sp.exaggeration   = (float) v;
        if (num_field(body, "cfm_steps", 1, 100, v))        sp.cfm_steps      = (int) v;

        if (!voice.empty()) {
            const bool found = voice.is_file ? std::filesystem::is_regular_file(voice.path)
                                             : std::filesystem::is_directory(voice.path);
            if (!found) throw bad_request(voice.is_file ? "voice_file not found" : "voice_dir not found");
        }

        std::lock_guard<std::mutex> lock(engine_mutex);
        const std::string wanted = voice_stamp(voice);
        if (wanted != installed_voice) {
            if (voice.empty())      engine->use_builtin_voice();
            else if (voice.is_file) engine->set_voice_file(voice.path);
            else                    engine->set_voice_dir(voice.path);
            installed_voice = wanted;
        }

        generating.store(true);
        SynthesisResult result;
        try {
            result = engine->synthesize(text, sp);
        } catch (const std::exception & e) {
            generating.store(false);
            if (std::strstr(e.what(), "cancelled") != nullptr) {
                send_error(res, 409, "cancelled");
                return;
            }
            throw;
        }
        generating.store(false);

        const double audio_ms = 1000.0 * (double) result.pcm.size() / (double) result.sample_rate;
        res.set_header("X-Audio-Ms", std::to_string(audio_ms));
        res.set_header("X-T3-Ms", std::to_string(result.t3_ms));
        res.set_header("X-S3Gen-Ms", std::to_string(result.s3gen_ms));
        res.set_content(wav_bytes(result.pcm, result.sample_rate), "audio/wav");
    }));

    server.Post("/v1/cancel", [&](const httplib::Request &, httplib::Response & res) {
        const bool was = generating.load();
        if (was) engine->cancel();
        res.set_content(json{{"cancelled", was}}.dump(), "application/json");
    });

    int port = params.port;
    if (port == 0) {
        port = server.bind_to_any_port(params.host);
        if (port < 0) {
            fprintf(stderr, "error: cannot bind %s\n", params.host.c_str());
            return 1;
        }
    } else if (!server.bind_to_port(params.host, port)) {
        fprintf(stderr, "error: cannot bind %s:%d\n", params.host.c_str(), port);
        return 1;
    }

    // One parsable line once requests can be served.
    fprintf(stdout, "chatterbox-server listening on http://%s:%d (models loaded in %.0f ms)\n",
            params.host.c_str(), port, load_ms);
    fflush(stdout);

    if (!server.listen_after_bind()) {
        fprintf(stderr, "error: the server stopped unexpectedly\n");
        return 1;
    }
    return 0;
}
