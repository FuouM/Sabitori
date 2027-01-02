# One command from an installed UVR checkpoint to a verified Sabitori model (PLAN.md Phase 6 part 2):
#   .\onboard.ps1 -Model NAME [-Backends directml,webgpu] [-Clip .scratch\clip20.wav] [-Force]
# Steps (each reuses its cached result while its inputs are unchanged; -Force redoes all of them):
#   1. family from the converters' --list; convert into the models dir (convert.py / convert_vr.py / convert_apollo.py)
#   2. golden on the clip with tools/golden/*_reference.py, cached in .scratch/golden/<model hash>/<clip>/<options>/
#   3. guarded `sabitori-cli probe` of every export graph a backend can run (rows pinned to a few)
#   4. `sabitori-cli --json separate --format wav32f` per backend, `compare` against the golden: min SDR per stem
#   5. planner bound (`plans[].estimate` of the separate JSON) >= measured `vramPeak`
# Ends with one line per backend and writes .scratch/onboard/<model>.json. Heavy steps take .scratch/heavy.lock
# (waits while another job holds it); converter and reference runs go through bg.ps1 / wait.ps1 (logs in .logs/).
# Needs SABITORI_UVR_DIR (or -UvrDir) and the debug CLI (target\debug\sabitori-cli.exe, or -Cli). Exit 0 = all PASS.
# -Msst: MODEL is an MSST checkpoint of tools/hf/models.json (an entry with an `msst` block) instead of a UVR one:
# convert.py --msst, golden tools/golden/msst_reference.py (MSST's own demix); no UVR install needed.
# -Deformer: MODEL is a DeFormer checkpoint of tools/hf/models.json (an entry with a `deformer` block): convert.py
# --deformer, golden tools/golden/deformer_reference.py (Meta's Separator); no UVR install needed.
# -StemFission: MODEL is a Stem Fission model of tools/hf/models.json (an entry with a `stemFission` block): convert.py
# --stem-fission, golden tools/golden/stem_fission_reference.py (Meta's StemSeparator); no UVR install needed. The clip's
# length must be a multiple of 4 s (see the reference script).
param(
    [Parameter(Mandatory)][string]$Model,
    [string]$Backends = 'directml,webgpu',
    [string]$Clip = '.scratch\clip20.wav',
    [switch]$Force,
    [string]$UvrDir = $env:SABITORI_UVR_DIR,
    [string]$Cli = 'target\debug\sabitori-cli.exe',
    [switch]$Msst,
    [switch]$Deformer,
    [switch]$StemFission
)
$ErrorActionPreference = 'Stop'
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
$Root = $PSScriptRoot
Set-Location $Root

# SDR bars: 100 dB, except the ill-conditioned models PLAN.md documents (Phase 2 karaoke Roformers, Phase 4 Bandit and
# Apollo Vocal_Restore; Phase 10 investigates them): their floor is the documented minimum, rounded down.
$DefaultBar = 100
$Floors = @{
    'model_bandit_plus_dnr_sdr_11.47'                     = 68  # 68.7-93.4 dB, torch vs itself as far
    'Vocal_Restore'                                       = 84  # 84.7-86.8 dB on lowpassed clips
    'mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956' = 90  # 91 dB (60 s), 90.8 on clip44
    'Karaoke_GaboxV1'                                     = 89  # 89.4-89.5 dB
    'htdemucs_6s.th'                                      = 95  # quiet piano stem: 96.0-98.2 dB (clip44)
    'deformer_s'                                          = 75  # near-silent stems (sitar -62 dBFS: 76.6 dB); error -136 dBFS or less on all 12
}
$ProbeRows = 8          # rows a sliced stage is probed with
$SeparateTimeout = if ($StemFission) { 5400 } else { 900 }  # seconds per separate run (v1-Large: 9 passes per chunk)
$ProbeTimeout = 300     # seconds per probe
$IdenticalDb = 999     # SDR recorded for a channel identical to the golden

if (@($Msst, $Deformer, $StemFission | Where-Object { $_ }).Count -gt 1) { throw '-Msst, -Deformer and -StemFission exclude each other' }
$Hub = $Msst -or $Deformer -or $StemFission  # a models.json checkpoint, not one of the UVR install
if (-not $Hub) {
    if (-not $UvrDir) { throw 'set SABITORI_UVR_DIR (the UVR install) or pass -UvrDir' }
    $env:SABITORI_UVR_DIR = $UvrDir
}
if (-not $env:SABITORI_MODELS_DIR) { $env:SABITORI_MODELS_DIR = Join-Path $Root 'models' }
$env:PYTHONWARNINGS = 'ignore'
$env:MIMALLOC_PURGE_DELAY = '0'  # the golden scripts import torch before sabiconv, which sets it for the converters
$Py = Join-Path $Root 'tools\.venv\Scripts\python.exe'
$Cli = (Resolve-Path $Cli).Path
$Clip = (Resolve-Path $Clip).Path
$LockPath = Join-Path $Root '.scratch\heavy.lock'
$LockTag = "onboard $Model pid $PID"
$Name = [IO.Path]::GetFileNameWithoutExtension($Model)
if ([IO.Path]::GetExtension($Model) -notin '.ckpt', '.pth', '.bin', '.safetensors') { $Name = $Model }
$Safe = $Name -replace '[^\w.-]', '_'
$StateDir = Join-Path $Root ".scratch\onboard\$Safe"
New-Item -ItemType Directory -Force $StateDir, (Join-Path $Root '.logs') | Out-Null
$StatePath = Join-Path $StateDir 'state.json'
$Utf8 = New-Object System.Text.UTF8Encoding $false

function Get-TextHash([string]$Text) {
    $sha = [Security.Cryptography.SHA256]::Create()
    -join ($sha.ComputeHash($Utf8.GetBytes($Text)) | ForEach-Object { $_.ToString('x2') })
}
function Get-FileSha([string]$Path) {
    $s = [IO.File]::OpenRead($Path)
    try { $h = [Security.Cryptography.SHA256]::Create().ComputeHash($s) } finally { $s.Dispose() }
    -join ($h | ForEach-Object { $_.ToString('x2') })
}
function Get-Stamp([string]$Path) { $f = Get-Item -LiteralPath $Path; "$($f.Name):$($f.Length):$($f.LastWriteTimeUtc.Ticks)" }
function Read-Json([string]$Path) {
    if (Test-Path -LiteralPath $Path) { Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json } else { $null }
}
function Write-Json($Obj, [string]$Path) { [IO.File]::WriteAllText($Path, ($Obj | ConvertTo-Json -Depth 12), $Utf8) }
function Quote([string]$s) { $s -replace "'", "''" }

# ---- heavy.lock: one GPU/heavy job machine-wide
function Enter-HeavyLock {
    $told = $false
    while ($true) {
        try {
            $fs = [IO.File]::Open($LockPath, 'CreateNew', 'Write', 'None')
            $b = $Utf8.GetBytes($LockTag); $fs.Write($b, 0, $b.Length); $fs.Dispose()
            return
        } catch [System.IO.IOException] {
            if (-not $told) { Write-Host "waiting for .scratch\heavy.lock ($(Get-Content $LockPath -Raw -ErrorAction SilentlyContinue))"; $told = $true }
            Start-Sleep -Seconds 2
        }
    }
}
# ---- GPU safety: sabitori-cli's ledger (<models dir>\.gpu-safety.json) runs a graph on a GPU backend only once it
# is proven there (probes pass --prove, one graph per process) and locks all GPU work at the first device fault, or
# when a process ended during a graph's first GPU run (a hang, a crash, a timeout kill), until a person clears it
# (`sabitori-cli gpu-safety --clear`). Checked before and after every GPU step: the first fault stops the onboard.
# Embargoed models never run on a GPU (a model whose graphs hung the GPU, until its fix is proven; PLAN.md).
$GpuEmbargo = @()
function Assert-GpuAllowed([string[]]$StepBackends) {
    if (-not ($StepBackends | Where-Object { $_ -ne 'cpu' })) { return }
    if ($GpuEmbargo -contains $Name) { throw "${Name}: embargoed from GPU runs (it hung the GPU)" }
    $s = (& $Cli --json gpu-safety) -join "`n" | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0 -or -not $s) { throw "sabitori-cli gpu-safety failed (exit $LASTEXITCODE)" }
    if ($s.lockout) {
        throw "GPU work is locked: $($s.lockout.message) ($($s.lockout.file) on $($s.lockout.backend)); check the GPU, then sabitori-cli gpu-safety --clear"
    }
}
function Exit-HeavyLock {
    if ((Get-Content $LockPath -Raw -ErrorAction SilentlyContinue) -eq $LockTag) { Remove-Item -Force $LockPath -ErrorAction SilentlyContinue }
}

# A heavy Python job through bg.ps1 (detached, BelowNormal, log .logs/<name>.log); the job drops the lock when it ends.
function Invoke-HeavyJob([string]$JobName, [string]$Command) {
    Enter-HeavyLock
    try {
        & (Join-Path $Root 'bg.ps1') -Name $JobName -Command "try { $Command } finally { if ((Get-Content '$(Quote $LockPath)' -Raw -ErrorAction SilentlyContinue) -eq '$(Quote $LockTag)') { Remove-Item -Force '$(Quote $LockPath)' } }" | Out-Host
        do { $out = @(& (Join-Path $Root 'wait.ps1') -Name $JobName -Timeout 160) } while ($out[0] -eq 'RUNNING')
    } finally { Exit-HeavyLock }
    if ($out[0] -match '^DONE (-?\d+)$') { $code = [int]$Matches[1] } else { $code = -1 }
    if ($code -ne 0) { $out | Out-Host }
    $code
}

# A native command in the foreground with stdout/stderr to files; returns the exit code (-999 on timeout, killed).
function Invoke-Native([string]$Exe, [string[]]$Argv, [string]$Stdout, [string]$Stderr, [int]$TimeoutSec) {
    $argStr = ($Argv | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }) -join ' '
    $p = Start-Process -FilePath $Exe -ArgumentList $argStr -NoNewWindow -PassThru -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
    $null = $p.Handle
    if (-not $p.WaitForExit($TimeoutSec * 1000)) { $p.Kill(); $p.WaitForExit(); return -999 }
    $p.ExitCode
}

$state = Read-Json $StatePath
if (-not $state -or $Force) { $state = [pscustomobject]@{} }
function Set-State([string]$Key, $Value) { $state | Add-Member -NotePropertyName $Key -NotePropertyValue $Value -Force; Write-Json $state $StatePath }

$summary = [ordered]@{ model = $Name; clip = $Clip; started = (Get-Date).ToString('s'); steps = [ordered]@{}; backends = [ordered]@{} }
function Step([string]$Key, [bool]$Cached, [double]$Seconds) { $summary.steps[$Key] = [ordered]@{ cached = $Cached; seconds = [math]::Round($Seconds, 1) } }
$sw = [Diagnostics.Stopwatch]::StartNew()

# ---------------------------------------------------------------- 1. family, then convert
$folders = @(
    @{ Dir = 'MDX_Net_Models'; Ext = '.ckpt'; Converter = 'convert.py'; Reference = 'mdxc_reference.py' },
    @{ Dir = 'VR_Models'; Ext = '.pth'; Converter = 'convert_vr.py'; Reference = 'vr_reference.py' },
    @{ Dir = 'Apollo_Models'; Ext = '.ckpt'; Converter = 'convert_apollo.py'; Reference = 'apollo_reference.py' },
    @{ Dir = 'Apollo_Models'; Ext = '.bin'; Converter = 'convert_apollo.py'; Reference = 'apollo_reference.py' }
)
$hit = $null
$hubArg = @()
if ($Hub) {
    # convert.py --msst|--deformer|--stem-fission --list downloads the checkpoint into .references (checksum checked)
    $source = if ($Msst) { 'msst' } elseif ($Deformer) { 'deformer' } else { 'stem-fission' }
    $hit = @{ Converter = 'convert.py'; Reference = "$($source.Replace('-', '_'))_reference.py" }
    $hubArg = @("--$source")
    $code = Invoke-Native $Py @((Join-Path $Root 'tools\convert.py'), "--$source", '--list', '--model', $Model) (Join-Path $StateDir 'list.txt') (Join-Path $StateDir 'list.err') $(if ($StemFission) { 7200 } else { 1800 })
    if ($code -ne 0) { throw "convert.py --$source --list failed for $Model (exit $code): $(Get-Content (Join-Path $StateDir 'list.err') -Raw)" }
    $ModelFile = Get-ChildItem -LiteralPath (Join-Path $Root ".references\$source-weights") -File | Where-Object { $_.Extension -ne '.checked' } | Where-Object { $_.BaseName -eq $Name -or $_.Name -eq $Model } | Select-Object -First 1 -ExpandProperty FullName
    if (-not $ModelFile) { throw "$Model was not downloaded into .references\$source-weights" }
} else {
    foreach ($f in $folders) {
        $p = Join-Path $UvrDir "models\$($f.Dir)\$Name$($f.Ext)"
        if (Test-Path -LiteralPath $p) { $hit = $f; $ModelFile = $p; break }
    }
    if (-not $hit) { throw "$Name is not a .ckpt in MDX_Net_Models, a .pth in VR_Models or a .ckpt/.bin in Apollo_Models of $UvrDir" }
}
$detectKey = Get-Stamp $ModelFile
$sw.Restart()
if ($state.detect -and $state.detect.key -eq $detectKey) {
    $detect = $state.detect; $cached = $true
} else {
    $listOut = Join-Path $StateDir 'list.txt'
    # a Stem Fission model is several files, so a hub model is asked for by its models.json name
    $listName = if ($Hub) { $Model } else { Split-Path $ModelFile -Leaf }
    $code = Invoke-Native $Py (@((Join-Path $Root "tools\$($hit.Converter)")) + $hubArg + @('--list', '--model', $listName)) $listOut (Join-Path $StateDir 'list.err') 300
    $line = Get-Content $listOut | Where-Object { $_ -match '^(.+?)\s+\[([0-9a-f]{32})\]\s+(.*)$' } | Select-Object -First 1
    if ($code -ne 0 -or -not $line) { throw "$($hit.Converter) --list failed for $Name (exit $code): $(Get-Content (Join-Path $StateDir 'list.err') -Raw)" }
    $null = $line -match '^(.+?)\s+\[([0-9a-f]{32})\]\s+(.*)$'
    $file, $hash, $status = $Matches[1], $Matches[2], $Matches[3]
    if ($status -match 'unsupported' -or $status -notmatch 'supported \((.+)\)\s*$') { throw "${Name}: $status" }
    $kind = $Matches[1]
    $family = switch ($hit.Converter) { 'convert_vr.py' { 'VR' } 'convert_apollo.py' { 'Apollo' } default { ($kind -split ',')[0].Trim() } }
    $detect = [pscustomobject]@{ key = $detectKey; file = $file; hash = $hash; family = $family; converter = $hit.Converter; reference = $hit.Reference }
    Set-State 'detect' $detect; $cached = $false
}
Step 'detect' $cached $sw.Elapsed.TotalSeconds
$Family = $detect.family
$summary.family = $Family; $summary.hash = $detect.hash; $summary.file = $detect.file

$modelsDir = $env:SABITORI_MODELS_DIR
$exportStem = ([IO.Path]::GetFileNameWithoutExtension($detect.file)) -replace '[^A-Za-z0-9._-]', '_'
$exportGlob = switch ($detect.converter) { 'convert_vr.py' { "$exportStem-w512" } 'convert_apollo.py' { "$exportStem-c5" } default { "$exportStem-t*" } }
$sw.Restart()
$export = $null
if (-not $Force) {
    if ($state.exportDir -and (Test-Path -LiteralPath (Join-Path $state.exportDir 'manifest.json'))) { $export = $state.exportDir }
    else {
        $dirs = @(Get-ChildItem -Directory -LiteralPath $modelsDir -Filter $exportGlob -ErrorAction SilentlyContinue | Where-Object { Test-Path (Join-Path $_.FullName 'manifest.json') })
        if ($dirs.Count -eq 1) { $export = $dirs[0].FullName }
    }
}
$cached = [bool]$export
if (-not $export) {
    $res = Join-Path $StateDir 'convert.json'
    Remove-Item -Force -ErrorAction SilentlyContinue $res
    $forceArg = if ($Force) { ' --force' } else { '' }
    Write-Host "converting $($detect.file) ($Family)"
    $hubFlag = if ($Hub) { " $hubArg" } else { '' }
    $code = Invoke-HeavyJob "onboard_${Safe}_convert" "& '$(Quote $Py)' '$(Quote (Join-Path $Root "tools\$($detect.converter)"))'$hubFlag --model '$(Quote $detect.file)' --verify-audio '$(Quote $Clip)'$forceArg | Out-File -Encoding utf8 '$(Quote $res)'"
    $r = @(Read-Json $res)
    if ($code -ne 0 -or -not $r -or $r[0].error) { throw "conversion failed (exit $code): $(if ($r) { $r[0].error }) (log .logs\onboard_${Safe}_convert.log)" }
    $export = if ($r[0].out) { $r[0].out } else { $r[0].skipped }
}
$export = (Resolve-Path -LiteralPath $export).Path
Set-State 'exportDir' $export
Step 'convert' $cached $sw.Elapsed.TotalSeconds
$summary.export = $export
$manifest = Read-Json (Join-Path $export 'manifest.json')
# Export identity: the manifest's bytes plus every graph's size and time.
$exportKey = Get-TextHash ((@(Get-FileSha (Join-Path $export 'manifest.json')) + @(Get-ChildItem -LiteralPath $export -File | Sort-Object Name | ForEach-Object { Get-Stamp $_.FullName })) -join '|')
$cliKey = Get-Stamp $Cli

# ---------------------------------------------------------------- 2. golden
$refArgs = @()
if ($detect.converter -eq 'convert.py' -and $Family -in 'MDX23C', 'SCNet', 'Bandit') { $refArgs += '--device', 'cpu' }  # see AGENTS.md
if ($Msst) {
    # Sabitori's default MDX-C overlap. The reference runs on CUDA (fp32, TF32 off), except the families with FFTs
    # inside the network, where cuFFT keeps DC/Nyquist imaginary parts torch CPU and Sabitori drop (see AGENTS.md).
    # MSST scnet and mdx23c run on CPU as their UVR families do (see AGENTS.md).
    # sub_roformer: its subband filter bank runs FFTs, and its float32 modulation phases round as torch CPU computes them.
    $refDevice = if ($Family -in 'scnet', 'scnet_tran', 'scnet_masked', 'sc_former', 'scnet_roformer', 'mdx23c', 'sub_roformer') { 'cpu' } else { 'cuda' }
    $refArgs = @('--overlap', '2', '--device', $refDevice)
}
if ($Deformer) { $refArgs = @('--overlap', '2', '--device', 'cuda') }
if ($StemFission) { $refArgs = @('--overlap', '2', '--device', 'cuda') }
$refScript = Join-Path $Root "tools\golden\$($detect.reference)"
$clipSha = Get-FileSha $Clip
$clipBase = [IO.Path]::GetFileNameWithoutExtension($Clip)
$optHash = (Get-TextHash "$($detect.reference)|$($refArgs -join ' ')|$(Get-FileSha $refScript)").Substring(0, 12)
$golden = Join-Path $Root ".scratch\golden\$($detect.hash)\$clipBase-$($clipSha.Substring(0, 12))\$optHash"
$sw.Restart()
$cached = (Test-Path (Join-Path $golden "${clipBase}_timing.json")) -and -not $Force
if (-not $cached) {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $golden
    Write-Host "golden: $($detect.reference) $($refArgs -join ' ')"
    $extra = ($refArgs | ForEach-Object { " $_" }) -join ''
    $refModel = if ($Hub) { $detect.file } else { $ModelFile }
    $code = Invoke-HeavyJob "onboard_${Safe}_golden" "& '$(Quote $Py)' '$(Quote $refScript)' --model '$(Quote $refModel)' --input '$(Quote $Clip)' --out '$(Quote $golden)'$extra"
    if ($code -ne 0 -or -not (Test-Path (Join-Path $golden "${clipBase}_timing.json"))) { throw "golden failed (exit $code; log .logs\onboard_${Safe}_golden.log)" }
}
Step 'golden' $cached $sw.Elapsed.TotalSeconds
$summary.golden = $golden
$goldStems = @(Get-ChildItem -LiteralPath $golden -Filter '*.wav' | Sort-Object Name)
if ($Msst -and -not $manifest.targetInstrument -and @($manifest.instruments).Count -eq 2) {
    # As UVR runs a two-instrument MDX-C model, Sabitori writes the first instrument and the mix minus it (named by
    # UVR's secondary_stem, e.g. Instrumental), not the model's own second output, which MSST writes: compare the first.
    $goldStems = @($goldStems | Where-Object { $_.Name -like "*_($($manifest.instruments[0])).wav" })
}
if (-not $goldStems) { throw "no golden stems in $golden" }

# ---------------------------------------------------------------- 3. probes
# Graphs per backend: the sliced stages (the backend's variant) and every coarse plan for it (fusion as the plan says).
function Get-ProbeGraphs([string]$Backend) {
    $list = @()
    if ($manifest.family -eq 'vr') {
        $file = if ($Backend -eq 'webgpu' -and $manifest.onnxWebgpu) { $manifest.onnxWebgpu } else { $manifest.onnx }
        return , @([pscustomobject]@{ file = $file; dims = @('batch=1'); noFusion = $false })
    }
    $variantKey = if ($Backend -eq 'webgpu') { 'onnxWebgpu' } else { 'onnxDirectml' }
    $sets = @(@{ stages = $manifest.stages; noFusion = $false })
    foreach ($plan in @($manifest.plans)) {
        if ($plan -and $plan.backends -contains $Backend) { $sets += @{ stages = $plan.stages; noFusion = ($Backend -eq 'directml' -and $plan.dmlGraphFusion -eq $false) } }
    }
    foreach ($set in $sets) {
        foreach ($s in @($set.stages)) {
            $file = if ($s.$variantKey) { $s.$variantKey } else { $s.onnx }
            $dims = if ($s.rows) { @("rows=$([math]::Min([int]$s.rows.size, $ProbeRows))") } else { @() }
            # A stage marked directmlUnfused runs unfused on DirectML in every plan.
            $noFusion = $set.noFusion -or ($Backend -eq 'directml' -and $s.directmlUnfused -eq $true)
            if (-not ($list | Where-Object { $_.file -eq $file -and $_.noFusion -eq $noFusion })) {
                $list += [pscustomobject]@{ file = $file; dims = $dims; noFusion = $noFusion }
            }
        }
    }
    , $list
}

$backendList = $Backends -split '[,\s]+' | Where-Object { $_ }
$results = [ordered]@{}
foreach ($b in $backendList) { $results[$b] = [ordered]@{ backend = $b; problems = @() } }

$sw.Restart()
$probeKey = Get-TextHash "$exportKey|$cliKey|$ProbeRows"
$probeCache = $state.probe
$cached = $probeCache -and $probeCache.key -eq $probeKey -and -not $Force
if ($cached) {
    foreach ($b in $backendList) {
        $c = $probeCache.backends.$b
        if (-not $c) { $cached = $false; break }
    }
}
if (-not $cached) {
    $probeDir = Join-Path $StateDir 'probe'
    New-Item -ItemType Directory -Force $probeDir | Out-Null
    $perBackend = @{}
    foreach ($b in $backendList) { $perBackend[$b] = @() }
    # One probe process per graph covers every backend that runs it with the same settings.
    $jobs = [ordered]@{}
    foreach ($b in $backendList) {
        foreach ($g in (Get-ProbeGraphs $b)) {
            $k = "$($g.file)|$($g.noFusion)"
            if (-not $jobs.Contains($k)) { $jobs[$k] = [pscustomobject]@{ graph = $g; backends = @() } }
            $jobs[$k].backends += $b
        }
    }
    Write-Host "probing $($jobs.Count) graph(s) on $($backendList -join ', ')"
    Enter-HeavyLock
    try {
        $n = 0
        foreach ($j in $jobs.Values) {
            $n++
            Assert-GpuAllowed $j.backends
            $argv = @('--json', 'probe', '--prove', (Join-Path $export $j.graph.file))
            foreach ($b in $j.backends) { $argv += '--backend', $b }
            foreach ($d in $j.graph.dims) { $argv += '--dim', $d }
            if ($j.graph.noFusion) { $argv += '--no-fusion' }
            $out = Join-Path $probeDir "$n.json"
            $code = Invoke-Native $Cli $argv $out (Join-Path $probeDir "$n.err") $ProbeTimeout
            $rep = Read-Json $out
            Assert-GpuAllowed $j.backends
            foreach ($b in $j.backends) {
                $r = if ($rep) { @($rep.results) | Where-Object { $_.backend -eq $b } | Select-Object -First 1 } else { $null }
                $ok = $r -and -not $r.error -and $r.outputsFinite
                $err = if ($ok) { $null } elseif ($r.error) { $r.error } elseif ($r) { 'non-finite output' } else { "exit $code $((Get-Content (Join-Path $probeDir "$n.err") -Tail 2) -join ' | ')" }
                $perBackend[$b] += [ordered]@{ graph = $j.graph.file; dims = ($j.graph.dims -join ' '); noFusion = $j.graph.noFusion; ok = [bool]$ok
                    vramPeak = $(if ($r) { $r.vramPeak }); loadMs = $(if ($r) { $r.loadMs }); error = $err }
            }
        }
    } finally { Exit-HeavyLock }
    $pb = [ordered]@{}
    foreach ($b in $backendList) { $pb[$b] = $perBackend[$b] }
    $probeCache = [pscustomobject]@{ key = $probeKey; backends = [pscustomobject]$pb }
    Set-State 'probe' $probeCache
    $probeCache = $state.probe
}
Step 'probe' $cached $sw.Elapsed.TotalSeconds
foreach ($b in $backendList) {
    $p = @($probeCache.backends.$b)
    $results[$b].probes = $p
    foreach ($x in $p) { if (-not $x.ok) { $results[$b].problems += "probe $($x.graph): $($x.error)" } }
}

# ---------------------------------------------------------------- 4./5. separate, compare, bound vs peak
$bar = if ($Floors.ContainsKey($Name)) { $Floors[$Name] } else { $DefaultBar }
$summary.barDb = $bar
foreach ($b in $backendList) {
    $res = $results[$b]
    $sw.Restart()
    $sepKey = Get-TextHash "$exportKey|$cliKey|$b|$clipSha|$optHash"
    $prev = $state."separate_$b"
    $cached = $prev -and $prev.key -eq $sepKey -and -not $Force
    if (-not $cached) {
        $out = Join-Path $StateDir $b
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $out
        New-Item -ItemType Directory -Force $out | Out-Null
        Write-Host "separate on $b"
        Enter-HeavyLock
        try {
            Assert-GpuAllowed @($b)
            $code = Invoke-Native $Cli @('--json', 'separate', $Clip, '--model', $export, '--backend', $b, '--format', 'wav32f', '--out', $out) (Join-Path $out 'separate.json') (Join-Path $out 'separate.err') $SeparateTimeout
            Assert-GpuAllowed @($b)
        } finally { Exit-HeavyLock }
        $sep = Read-Json (Join-Path $out 'separate.json')
        $r = [ordered]@{ key = $sepKey; exit = $code; seconds = $null; vramPeak = $null; bound = $null; plans = $null; stems = @(); error = $null }
        if ($code -ne 0 -or -not $sep) {
            $r.error = "separate exit $code $((Get-Content (Join-Path $out 'separate.err') -Tail 3) -join ' | ')"
        } else {
            $r.seconds = $sep.seconds; $r.vramPeak = $sep.vramPeak; $r.plans = $sep.plans
            # One planned model per job here; the largest estimate is its bound.
            $estimates = @($sep.plans | Where-Object { $_ } | ForEach-Object { [double]$_.estimate })
            if ($estimates) { $r.bound = ($estimates | Measure-Object -Maximum).Maximum }
            foreach ($g in $goldStems) {
                $mine = Join-Path $out $g.Name
                $s = [ordered]@{ stem = $g.Name; sdrDb = $null; minDb = $null; lengthDifference = $null; error = $null }
                if (-not (Test-Path -LiteralPath $mine)) { $s.error = 'no such Sabitori output' }
                else {
                    $cj = Join-Path $out 'compare.json'
                    $cc = Invoke-Native $Cli @('--json', 'compare', $g.FullName, $mine) $cj (Join-Path $out 'compare.err') 300
                    $c = Read-Json $cj
                    if ($cc -ne 0 -or -not $c) { $s.error = "compare exit $cc" }
                    else {
                        # serde_json writes a non-finite SDR (identical channels) as null; kept as $IdenticalDb so the
                        # state file stays valid JSON
                        $s.sdrDb = @($c.sdrDb); $s.lengthDifference = $c.lengthDifference
                        $vals = @($c.sdrDb | ForEach-Object { if ($null -eq $_) { $IdenticalDb } else { [double]$_ } })
                        $s.minDb = ($vals | Measure-Object -Minimum).Minimum
                    }
                }
                $r.stems += $s
            }
        }
        Set-State "separate_$b" ([pscustomobject]$r)
        $prev = $state."separate_$b"
    }
    Step "separate_$b" $cached $sw.Elapsed.TotalSeconds
    $res.separate = $prev
    if ($prev.error) { $res.problems += $prev.error }
    $mins = @()
    foreach ($s in @($prev.stems)) {
        if ($s.error) { $res.problems += "$($s.stem): $($s.error)"; continue }
        if ($s.lengthDifference -ne 0) { $res.problems += "$($s.stem): length differs by $($s.lengthDifference)" }
        $mins += [double]$s.minDb
    }
    $res.sdrMinDb = if ($mins) { ($mins | Measure-Object -Minimum).Minimum } else { $null }
    if ($null -ne $res.sdrMinDb -and $res.sdrMinDb -lt $bar) { $res.problems += "SDR $([math]::Round($res.sdrMinDb, 2)) dB under the $bar dB bar" }
    $res.bound = $prev.bound; $res.vramPeak = $prev.vramPeak; $res.seconds = $prev.seconds
    if (-not $prev.error) {
        if ($null -eq $prev.bound) { $res.problems += 'separate JSON has no plans[].estimate' }
        elseif ($null -eq $prev.vramPeak) { $res.problems += 'separate JSON has no vramPeak' }
        elseif ([double]$prev.bound -lt [double]$prev.vramPeak) { $res.problems += 'planner bound under the measured peak' }
    }
    $res.pass = $res.problems.Count -eq 0
}

# ---------------------------------------------------------------- report
function Fmt($v, [string]$f) { if ($null -eq $v) { '?' } else { $f -f $v } }
$allPass = $true
$lines = @()
foreach ($b in $backendList) {
    $r = $results[$b]
    $sdr = if ($null -eq $r.sdrMinDb) { '?' } elseif ($r.sdrMinDb -ge $IdenticalDb) { 'inf' } else { '{0:N1}' -f $r.sdrMinDb }
    $bound = Fmt $(if ($null -ne $r.bound) { $r.bound / 1GB }) '{0:N2}'
    $peak = Fmt $(if ($null -ne $r.vramPeak) { $r.vramPeak / 1GB }) '{0:N2}'
    $verdict = if ($r.pass) { 'PASS' } else { 'FAIL' }
    $allPass = $allPass -and $r.pass
    $lines += "$Name ${b}: SDR min $sdr dB (bar $bar) | bound $bound GB >= peak $peak GB | time $(Fmt $r.seconds '{0:N1}') s | $verdict"
    foreach ($p in $r.problems) { Write-Host "  $b - $p" }
}
if ($allPass) {
    # The export ships this machine's proofs of its graphs (gpu-proofs.json), so its GPU runs need no first run elsewhere.
    $shipped = (& $Cli --json gpu-safety ship $export) -join "`n" | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0 -or -not $shipped) { throw "sabitori-cli gpu-safety ship $export failed (exit $LASTEXITCODE)" }
    $summary.proofsShipped = @($shipped.exports)[0].added
}
$summary.backends = $results
$summary.pass = $allPass
$summary.report = $lines
$summary.finished = (Get-Date).ToString('s')
Write-Json $summary (Join-Path $Root ".scratch\onboard\$Safe.json")
$lines
if (-not $allPass) { exit 1 }
