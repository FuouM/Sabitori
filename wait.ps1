# Waits for a job started by bg.ps1 and returns as soon as it ends (no fixed sleeps), or after -Timeout
# seconds (keep it under an eval cell's limit, ~160 s). Prints DONE <exit code> or RUNNING, then the log tail.
#   .\wait.ps1 -Name convert_x [-Timeout 160] [-Tail 20]
param(
    [Parameter(Mandatory)][string]$Name,
    [int]$Timeout = 160,
    [int]$Tail = 20
)
$logs = Join-Path $PSScriptRoot ".logs"
$log = Join-Path $logs "$Name.log"
$pidFile = Join-Path $logs "$Name.pid"
if (-not (Test-Path $pidFile)) { "NO JOB $Name"; exit 2 }
$id = [int](Get-Content $pidFile)
$p = Get-Process -Id $id -ErrorAction SilentlyContinue
if ($p) { $p | Wait-Process -Timeout $Timeout -ErrorAction SilentlyContinue }
$end = if (Test-Path $log) { Select-String -Path $log -Pattern '^\[bg\] exit (-?\d+)' | Select-Object -Last 1 } else { $null }
if ($end) { "DONE $($end.Matches[0].Groups[1].Value)" }
elseif (Get-Process -Id $id -ErrorAction SilentlyContinue) { "RUNNING" }
else { "DONE (no exit line: the job was killed)" }
if (Test-Path $log) { Get-Content $log -Tail $Tail }
