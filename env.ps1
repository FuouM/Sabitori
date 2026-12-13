# Dot-source to use the Rust toolchain: . .\env.ps1, then call & "$env:CARGO_HOME\bin\cargo.exe" (never a global cargo).
# The toolchain lives in .rust\ (setup_env.ps1 installs it) or in SABITORI_RUST_DIR, a toolchain shared with
# other checkouts. Machine-specific settings go in env.local.ps1 (gitignored), dot-sourced first.
$RootPath = $PSScriptRoot
if (Test-Path "$RootPath\env.local.ps1") { . "$RootPath\env.local.ps1" }
$RustRoot = if ($env:SABITORI_RUST_DIR) { $env:SABITORI_RUST_DIR } else { "$RootPath\.rust" }
if (-not (Test-Path "$RustRoot\.cargo\bin\cargo.exe")) {
    throw "no Rust toolchain in ${RustRoot}: run .\setup_env.ps1 or set SABITORI_RUST_DIR"
}

$env:RUSTUP_HOME = "$RustRoot\.rustup"
$env:CARGO_HOME = "$RustRoot\.cargo"

$BinPath = "$RustRoot\.cargo\bin"
if ($env:PATH -notlike "*$BinPath*") {
    $env:PATH = "$BinPath;" + $env:PATH
}

# Converted models (tools/convert.py output) for dev builds; the portable app defaults to models\ next to its exe.
if (-not $env:SABITORI_MODELS_DIR) {
    $env:SABITORI_MODELS_DIR = "$RootPath\models"
}

$SccacheExe = "$BinPath\sccache.exe"
if (Test-Path $SccacheExe) {
    $env:RUSTC_WRAPPER = $SccacheExe
    $env:SCCACHE_DIR = "$RustRoot\.sccache"
} else {
    $env:RUSTC_WRAPPER = ""
}

Write-Host "Local Rust environment loaded." -ForegroundColor Green
Write-Host "RUSTUP_HOME:   $env:RUSTUP_HOME"
Write-Host "CARGO_HOME:    $env:CARGO_HOME"
Write-Host "RUSTC_WRAPPER: $(if ($env:RUSTC_WRAPPER) { $env:RUSTC_WRAPPER } else { 'none' })"
& "$BinPath\rustc.exe" --version
