# Fetches the ONNX Runtime libraries with yojin's download_ort.ps1 (the yojin tag Cargo.toml pins) into -Dest (default:
# the repo root, where build.rs stages them from), then checks each against runtime.sha256, so a changed upstream
# file fails the build instead of shipping.
#   .github\runtime.ps1                      fetch and verify (CI)
#   .github\runtime.ps1 -Write -Dest DIR     fetch into DIR and write runtime.sha256 from those files (after a
#                                            version bump in download_ort.ps1; never edit the hashes by hand)
param([switch]$Write, [string]$Dest)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path "$PSScriptRoot\..").Path
if (-not $Dest) { $Dest = $root }
$sums = Join-Path $root "runtime.sha256"
# The libraries build.rs stages (yojin_build::WINDOWS_LIBRARIES).
$files = "DirectML.dll", "dxcompiler.dll", "onnxruntime.dll", "onnxruntime_providers_webgpu.dll", "vulkan-1.dll"

$tag = [regex]::Match((Get-Content "$root\Cargo.toml" -Raw), 'yojin = \{ git = "[^"]+", tag = "([^"]+)"').Groups[1].Value
if (-not $tag) { throw "no yojin tag in Cargo.toml" }
$yojin = Join-Path (Split-Path $root -Parent) "yojin"
if (-not (Test-Path $yojin)) { git clone --quiet --depth 1 --branch $tag https://github.com/FuouM/yojin $yojin }
& "$yojin\download_ort.ps1" -Dest $Dest

$hashes = foreach ($f in $files) { "$((Get-FileHash -Algorithm SHA256 (Join-Path $Dest $f)).Hash.ToLowerInvariant())  $f" }
if ($Write) {
    $hashes | Set-Content -Encoding ascii $sums
    "wrote $sums"
    return
}
$expected = Get-Content $sums
foreach ($line in $hashes) {
    if ($expected -notcontains $line) { throw "$($line -split '\s+', 2 | Select-Object -Last 1): sha256 differs from runtime.sha256 ($line)" }
    "ok $line"
}
