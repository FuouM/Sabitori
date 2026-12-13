# Starts the real app for automated GUI tests: builds the debug app (incremental), starts the Vite dev server if :1421 is
# free, then the debug exe with WebView2 remote debugging on -Port, and waits until CDP answers. Settings and the
# WebView2 profile stay in .scratch\gui (nothing in per-user folders). Set SABITORI_UVR_DIR first for the model catalog.
#   .\gui.ps1 [-Port 9333] [-Settings settings.json] [-NoBuild]   -> prints the CDP endpoint
#   .\gui.ps1 -Stop                                                -> closes the app and the Vite server it started
# Attach with omp's browser namespace: await browser.open({ name: "gui", app: "http://127.0.0.1:9333" }).
param([int]$Port = 9333, [string]$Settings = "settings.json", [switch]$NoBuild, [switch]$Stop)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$gui = Join-Path $root ".scratch\gui"
New-Item -ItemType Directory -Force $gui, (Join-Path $root ".logs") | Out-Null
$appPid = Join-Path $gui "app.pid"
$vitePid = Join-Path $gui "vite.pid"

function Stop-Tree([int]$id) { & taskkill.exe /PID $id /T /F 2>&1 | Out-Null }

if ($Stop) {
    if (Test-Path $appPid) {
        $p = Get-Process -Id ([int](Get-Content $appPid)) -ErrorAction SilentlyContinue
        if ($p) {
            $null = $p.CloseMainWindow()
            if (-not $p.WaitForExit(10000)) { Stop-Tree $p.Id; "app killed" } else { "app closed" }
        }
        Remove-Item $appPid
    }
    if (Test-Path $vitePid) { Stop-Tree ([int](Get-Content $vitePid)); Remove-Item $vitePid; "vite stopped" }
    exit 0
}

function Test-Port([int]$p) {
    foreach ($h in "127.0.0.1", "::1") { try { $c = New-Object Net.Sockets.TcpClient($h, $p); $c.Close(); return $true } catch {} }
    $false
}
function Wait-Until([scriptblock]$ok, [string]$what, [Diagnostics.Process]$proc) {
    $t = [Diagnostics.Stopwatch]::StartNew()
    while (-not (& $ok)) {
        if ($proc -and $proc.HasExited) { throw "$what`: process exited with $($proc.ExitCode)" }
        if ($t.Elapsed.TotalSeconds -gt 60) { throw "$what`: no answer after 60 s" }
        Start-Sleep -Milliseconds 250
    }
}

if (Test-Path $appPid) {
    if (Get-Process -Id ([int](Get-Content $appPid)) -ErrorAction SilentlyContinue) { throw "the app is already running (.\gui.ps1 -Stop)" }
}
if (Test-Port $Port) { throw "port $Port is in use" }

. "$root\env.ps1" *> $null
if (-not $NoBuild) {
    # cmd redirects cargo's stderr progress (PowerShell 5 turns it into errors under ErrorActionPreference Stop).
    & cmd.exe /c "`"$env:CARGO_HOME\bin\cargo.exe`" build -p sabitori > `"$root\.logs\gui_build.log`" 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "build failed: .logs\gui_build.log" }
}

if (-not (Test-Port 1421)) {
    $vite = Start-Process cmd -WindowStyle Hidden -PassThru -WorkingDirectory $root -ArgumentList "/c", "npm run dev > `"$root\.logs\gui_vite.log`" 2>&1"
    $vite.Id | Out-File -Encoding ascii $vitePid
    Wait-Until { Test-Port 1421 } "vite" $null
}

$env:SABITORI_SETTINGS = Join-Path $gui $Settings
$env:WEBVIEW2_USER_DATA_FOLDER = Join-Path $gui "webview"
$env:WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS = "--remote-debugging-port=$Port"
# Through cmd with ShellExecute, like Vite: Start-Process -Redirect* starts the app with handle inheritance, so it held
# this script's stdout and a caller piping the output (`.\gui.ps1 | tail`) waited until the app closed.
# cmd /c strips the outer quotes of the command line, so it is wrapped in one more pair.
$host_ = Start-Process cmd -WindowStyle Hidden -PassThru -WorkingDirectory $root -ArgumentList "/c", `
    "`"`"$root\target\debug\sabitori.exe`" > `"$root\.logs\gui_app.out.log`" 2> `"$root\.logs\gui_app.err.log`"`""
Wait-Until { Test-Port $Port } "CDP" $host_
$app = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($host_.Id) AND Name='sabitori.exe'"
$app.ProcessId | Out-File -Encoding ascii $appPid
"app pid $($app.ProcessId); CDP http://127.0.0.1:$Port; settings $env:SABITORI_SETTINGS"
