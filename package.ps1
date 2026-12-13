# Builds the portable Windows release: release\Sabitori\ and release\Sabitori-<version>-windows-x64.zip.
# The folder holds the app (UI embedded) and the CLI built with the `dist` profile, the ONNX Runtime DLLs
# (..\yojin\download_ort.ps1 -Dest .), the Vulkan loader for `--vulkan`, the VC++ runtime DLLs those DLLs
# import (app-local, from the installed Visual Studio's redistributable), LICENSE, THIRD-PARTY-NOTICES.txt
# (notices.ps1), the runtime libraries' own license files in licenses\, an empty models\ folder and
# update.json (every file with its size and sha256, for in-app updates; signed into update.json.sig when
# SABITORI_UPDATE_KEY holds the release key, as on CI).
# Copy it anywhere: settings.json and models\ live next to the exe. Model conversion needs a source checkout
# (tools\.venv); the portable app says so in Models > Import models.
param(
    [string]$Out = "$PSScriptRoot\release\Sabitori"
)
$ErrorActionPreference = "Stop"

. "$PSScriptRoot\env.ps1" | Out-Null
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$cargo = "$env:CARGO_HOME\bin\cargo.exe"

$prevDir = $PWD.Path
Set-Location $PSScriptRoot
try {
    $runtime = "onnxruntime.dll", "DirectML.dll", "onnxruntime_providers_webgpu.dll", "dxcompiler.dll", "vulkan-1.dll"
    foreach ($dll in $runtime) {
        if (-not (Test-Path $dll)) { throw "$dll missing: run ..\yojin\download_ort.ps1 -Dest ." }
    }
    if (-not (Test-Path "runtime-licenses")) { throw "runtime-licenses missing: run ..\yojin\download_ort.ps1 -Dest ." }
    # The VC++ runtime DLLs onnxruntime.dll and the WebGPU EP import (sabitori*.exe need vcruntime140 only).
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { throw "vswhere.exe not found: install Visual Studio (Desktop C++), it carries the VC++ redistributable" }
    $vs = & $vswhere -latest -products * -property installationPath
    $crtDir = Get-ChildItem (Join-Path $vs "VC\Redist\MSVC\*\x64\Microsoft.VC14*.CRT") -Directory | Sort-Object FullName | Select-Object -Last 1
    if (-not $crtDir) { throw "no VC++ redistributable under $vs\VC\Redist\MSVC" }
    $crt = "msvcp140.dll", "msvcp140_1.dll", "msvcp140_atomic_wait.dll", "vcruntime140.dll", "vcruntime140_1.dll"

    npm run build
    if ($LASTEXITCODE -ne 0) { throw "frontend build failed" }
    # custom-protocol embeds dist\ into the exe (what `tauri build` adds).
    & $cargo build --profile dist -p sabitori --features tauri/custom-protocol
    if ($LASTEXITCODE -ne 0) { throw "app build failed" }
    & $cargo build --profile dist -p sabitori-cli
    if ($LASTEXITCODE -ne 0) { throw "CLI build failed" }

    if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
    New-Item -ItemType Directory -Force "$Out\models" | Out-Null
    Copy-Item "target\dist\sabitori.exe", "target\dist\sabitori-cli.exe" $Out
    Copy-Item $runtime $Out
    foreach ($dll in $crt) { Copy-Item (Join-Path $crtDir.FullName $dll) $Out }
    Copy-Item "LICENSE" $Out
    Copy-Item "runtime-licenses" "$Out\licenses" -Recurse
    & "$PSScriptRoot\notices.ps1" -Out "$Out\THIRD-PARTY-NOTICES.txt"

    $version = (Get-Content "src-tauri\tauri.conf.json" -Raw | ConvertFrom-Json).version
    & "target\dist\sabitori-cli.exe" update-manifest $Out --version $version
    if ($LASTEXITCODE -ne 0) { throw "update.json failed" }
    $zip = Join-Path (Split-Path $Out -Parent) "Sabitori-$version-windows-x64.zip"
    if (Test-Path $zip) { Remove-Item -Force $zip }
    tar.exe -a -c -f $zip -C (Split-Path $Out -Parent) (Split-Path $Out -Leaf)
    if ($LASTEXITCODE -ne 0) { throw "zip failed" }
    # The release's own update.json (next to the zip) also names the zip, which updates take files from.
    & "target\dist\sabitori-cli.exe" update-manifest $Out --version $version --archive $zip --out (Split-Path $zip -Parent)
    if ($LASTEXITCODE -ne 0) { throw "release update.json failed" }

    $size = "{0:N0} MB" -f ((Get-Item $zip).Length / 1MB)
    Write-Host "Portable build: $Out" -ForegroundColor Green
    Write-Host "Archive: $zip ($size)" -ForegroundColor Green
}
finally {
    Set-Location $prevDir
}
