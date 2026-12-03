<#
.SYNOPSIS
  Packages the Windows x64 runtime of chatterbox-server: the server, the ggml
  libraries, app-local copies of the Visual C++ runtime, the licences and a
  manifest.json (file names, sizes, SHA-256, commit, backend), as a folder
  and a zip under dist\.

.DESCRIPTION
  Run after a Release build made with -DGGML_NATIVE=OFF (the CPU floor is
  then the explicit GGML_AVX/AVX2/FMA/F16C/BMI2 options, not this machine's
  processor) and -DGGML_VULKAN=ON:

    cmake -S . -B build -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON
    cmake --build build --config Release --target chatterbox-server
    powershell -File scripts\package-runtime.ps1

  The build must be of a clean checkout: the manifest records HEAD.

.PARAMETER Build
  The CMake build directory. Default: build.

.PARAMETER Out
  Where the folder and the zip are written. Default: dist.
#>
param(
    [string]$Build = 'build',
    [string]$Out = 'dist'
)
$ErrorActionPreference = 'Stop'
$src = Split-Path -Parent $PSScriptRoot
$Build = Join-Path $src $Build
$Out = Join-Path $src $Out

Push-Location $src
try {
    $commit = (git rev-parse HEAD).Trim()
    if (git status --porcelain --untracked-files=no) { throw 'the checkout has changes: commit them first, the manifest records HEAD' }
    $repo = (git remote get-url origin).Trim()
} finally { Pop-Location }

$cache = Get-Content (Join-Path $Build 'CMakeCache.txt')
if (-not ($cache -match '^GGML_NATIVE:BOOL=OFF')) { throw 'the build was made with GGML_NATIVE on: it only runs on processors like this one' }
$backend = if ($cache -match '^GGML_VULKAN:BOOL=ON') { 'vulkan' } else { 'cpu' }
$openmp = [bool]($cache -match '^GGML_OPENMP:BOOL=ON')

$name = "chatterbox-runtime-windows-x64-$backend"
$dir = Join-Path $Out $name
if (Test-Path $dir) { Remove-Item $dir -Recurse -Force }
New-Item -ItemType Directory -Force $dir | Out-Null

Copy-Item (Join-Path $Build 'Release\chatterbox-server.exe') $dir
Get-ChildItem (Join-Path $Build 'bin\Release') -Filter 'ggml*.dll' | Copy-Item -Destination $dir

# App-local Visual C++ runtime, so the server does not depend on the
# redistributable being installed. vcomp140.dll only for an OpenMP build.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -prerelease -products * -property installationPath
$redist = Get-ChildItem (Join-Path $vs 'VC\Redist\MSVC') -Directory |
    Where-Object { Test-Path (Join-Path $_.FullName 'x64') } |
    Sort-Object Name -Descending | Select-Object -First 1
if (-not $redist) { throw "no Visual C++ redistributable folder under $vs" }
$crt = Get-ChildItem (Join-Path $redist.FullName 'x64') -Directory -Filter 'Microsoft.VC*.CRT' | Select-Object -First 1
foreach ($f in 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') {
    Copy-Item (Join-Path $crt.FullName $f) $dir
}
if ($openmp) {
    $omp = Get-ChildItem (Join-Path $redist.FullName 'x64') -Directory -Filter 'Microsoft.VC*.OpenMP' | Select-Object -First 1
    Copy-Item (Join-Path $omp.FullName 'vcomp140.dll') $dir
}

# Licences: this project's, then one notices file with each dependency's.
Copy-Item (Join-Path $src 'LICENSE') (Join-Path $dir 'LICENSE-chatterbox.cpp.txt')
$notices = New-Object System.Text.StringBuilder
$add = {
    param($Title, $Path)
    if (-not (Test-Path $Path)) { throw "licence file missing: $Path" }
    [void]$notices.AppendLine(('=' * 78)).AppendLine($Title).AppendLine(('=' * 78))
    [void]$notices.AppendLine((Get-Content $Path -Raw)).AppendLine()
}
& $add 'ggml' (Join-Path $src 'ggml\LICENSE')
foreach ($d in Get-ChildItem (Join-Path $src 'third_party') -Directory | Sort-Object Name) {
    $lic = Get-ChildItem $d.FullName -File | Where-Object { $_.Name -match '^(LICENSE|COPYING)' } | Select-Object -First 1
    if ($lic) { & $add $d.Name $lic.FullName }
}
$utf8 = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllText((Join-Path $dir 'THIRD-PARTY-NOTICES.txt'), $notices.ToString(), $utf8)

$files = Get-ChildItem $dir -File | Sort-Object Name | ForEach-Object {
    [ordered]@{
        name   = $_.Name
        size   = $_.Length
        sha256 = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower()
    }
}
$manifest = [ordered]@{
    upstream = [ordered]@{ repo = $repo; commit = $commit }
    target   = 'x86_64-pc-windows-msvc'
    backend  = $backend
    openmp   = $openmp
    files    = @($files)
}
[IO.File]::WriteAllText((Join-Path $dir 'manifest.json'), ($manifest | ConvertTo-Json -Depth 5), $utf8)

$zip = Join-Path $Out "$name-$($commit.Substring(0, 7)).zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path (Join-Path $dir '*') -DestinationPath $zip
$z = Get-Item $zip
"{0}  {1:N1} MB  sha256 {2}" -f $z.FullName, ($z.Length / 1MB), (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
