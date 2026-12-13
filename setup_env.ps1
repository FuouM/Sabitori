# Installs a self-contained Rust toolchain under .rust\ (never touches the user profile).
$ErrorActionPreference = "Stop"
$RootPath = $PSScriptRoot
New-Item -ItemType Directory -Force -Path "$RootPath\.rust\.rustup", "$RootPath\.rust\.cargo" | Out-Null

$env:RUSTUP_HOME = "$RootPath\.rust\.rustup"
$env:CARGO_HOME = "$RootPath\.rust\.cargo"
$BinPath = "$RootPath\.rust\.cargo\bin"

if (-not (Test-Path "$BinPath\cargo.exe")) {
    Write-Host "Downloading rustup-init.exe..."
    curl.exe -L -o "$RootPath\.rust\rustup-init.exe" https://win.rustup.rs/x86_64
    if (-not (Test-Path "$RootPath\.rust\rustup-init.exe")) { throw "Failed to download rustup-init.exe" }
    Write-Host "Installing Rust locally..."
    $p = Start-Process -FilePath "$RootPath\.rust\rustup-init.exe" -ArgumentList "-y", "--no-modify-path", "--default-toolchain", "stable", "--profile", "default" -NoNewWindow -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "rustup-init failed ($($p.ExitCode))" }
} else {
    Write-Host "Rust already installed, skipping." -ForegroundColor DarkGray
}

# sccache into the local cargo bin (clear the wrapper so cargo can compile it).
if (-not (Test-Path "$BinPath\sccache.exe")) {
    Write-Host "Installing sccache..." -ForegroundColor Cyan
    $env:PATH = "$BinPath;$env:PATH"
    $env:RUSTC_WRAPPER = ""
    & "$BinPath\cargo.exe" install sccache --locked
    if ($LASTEXITCODE -ne 0) { throw "sccache installation failed" }
} else {
    Write-Host "sccache already installed, skipping." -ForegroundColor DarkGray
}
