# Starts a long job detached (it survives the caller's shell or eval kernel), at BelowNormal priority.
# Output goes to .logs/<Name>.log, ending with "[bg] exit <code>"; the process id goes to .logs/<Name>.pid.
# Wait for it with wait.ps1, which returns the moment the job ends:
#   .\bg.ps1 -Name convert_x -Command "& tools\.venv\Scripts\python.exe tools\convert.py --model X"
#   .\wait.ps1 -Name convert_x
param(
    [Parameter(Mandatory)][string]$Name,
    [Parameter(Mandatory)][string]$Command
)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$logs = Join-Path $root ".logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs "$Name.log"
Remove-Item -Force -ErrorAction SilentlyContinue $log, (Join-Path $logs "$Name.pid")
$inner = @"
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
Set-Location '$root'
`$global:LASTEXITCODE = 0
try { & { $Command } *>> '$log'; `$code = `$LASTEXITCODE } catch { `$_ *>> '$log'; `$code = 1 }
"[bg] exit `$code" *>> '$log'
"@
$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($inner))
$p = Start-Process powershell -WindowStyle Hidden -PassThru -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', $encoded
$p.Id | Out-File -Encoding ascii (Join-Path $logs "$Name.pid")
"started $Name (pid $($p.Id)), log $log"
