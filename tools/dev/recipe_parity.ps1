param([Parameter(Mandatory)][string]$UvrDir, [string]$Only = '', [string]$Backend = 'directml')
# Recipe parity: UVR goldens and guarded CLI runs per recipe kind on .scratch\clip20.wav, one heavy job at a time.
# -Only ensemble,secondary,deverb,denoise,split_bve,split_kara. Needs the debug CLI and the window-256 VR exports.
$ErrorActionPreference = 'Continue'
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
$env:SABITORI_UVR_DIR = $UvrDir
$env:SABITORI_MODELS_DIR = "$root\models"
$env:PYTHONWARNINGS = 'ignore'
$py = "$root\tools\.venv\Scripts\python.exe"
$cli = "$root\target\debug\sabitori-cli.exe"
$clip = "$root\.scratch\clip20.wav"
$g = "$root\.scratch\pr\gold"
$o = "$root\.scratch\pr\out"
$mdx = "$UvrDir\models\MDX_Net_Models"
$vrm = "$UvrDir\models\VR_Models"
$lock = "$root\.scratch\heavy.lock"
while (Test-Path $lock) { "waiting for lock: $(Get-Content $lock)"; Start-Sleep 10 }
Set-Content -Path $lock -Value 'PipelineRecipes parity'

function Want($name) { -not $Only -or ($Only -split ',') -contains $name }
function Py { & $py @args 2>&1 | Select-Object -Last 3 | ForEach-Object { "  py: $_" } }
function RunSep($name, [string[]]$cliArgs) {
    $dir = "$o\$name"
    New-Item -ItemType Directory -Force $dir | Out-Null
    $all = @('--json', 'separate', $clip, '--out', $dir, '--backend', $Backend) + $cliArgs
    $json = & $cli @all 2>"$dir\stderr.log" | Out-String | ConvertFrom-Json
    if (-not $json -or $json.error) { "  CLI ERROR $($json.error) $((Get-Content "$dir\stderr.log" -Tail 3) -join ' | ')"; return }
    "  cli $name ok: {0:N1} s, peak {1:N2} GiB, files: {2}" -f $json.seconds, ($json.vramPeak / 1GB), (($json.files[0].stems | ForEach-Object { Split-Path $_.path -Leaf }) -join ', ')
}
function Cmp($label, $ref, $est) {
    if (-not (Test-Path -LiteralPath $ref)) { "  $label MISSING ref $ref"; return }
    if (-not (Test-Path -LiteralPath $est)) { "  $label MISSING est $est"; return }
    $c = & $cli --json compare $ref $est | ConvertFrom-Json
    "  {0}: SDR {1} dB, max|d| {2:E2}, len diff {3}" -f $label, (($c.sdrDb | ForEach-Object { '{0:N1}' -f $_ }) -join ' / '), $c.maxAbsDiff, $c.lengthDifference
}

try {
    # Member goldens (UVR code on clip20)
    foreach ($m in @(@('kim', 'Kim_Vocal_2', @()), @('kim_dn', 'Kim_Vocal_2', @('--denoise')), @('inst3', 'UVR-MDX-NET-Inst_HQ_3', @()), @('inst3_dn', 'UVR-MDX-NET-Inst_HQ_3', @('--denoise')))) {
        if (-not (Test-Path "$g\$($m[0])\clip20_(Vocals).wav")) {
            "golden mdx $($m[0])"; Py "$root\tools\golden\mdx_reference.py" --model "$mdx\$($m[1]).onnx" --input $clip --out "$g\$($m[0])" @($m[2])
        }
    }
    if (-not (Test-Path "$g\hp1\clip20_(Vocals).wav")) { "golden vr hp1"; Py "$root\tools\golden\vr_reference.py" --model "$vrm\1_HP-UVR.pth" --input $clip --out "$g\hp1" }

    if (Want 'ensemble') {
        "=== ensemble Max Spec/Min Spec, PCM_16 (Vocals/Instrumental): 1_HP-UVR, Kim_Vocal_2, UVR-MDX-NET-Inst_HQ_3"
        foreach ($s in @(@('Vocals', 'Max Spec'), @('Instrumental', 'Min Spec'))) {
            Py "$root\tools\golden\ensemble_reference.py" --algorithm $s[1] --wav-type PCM_16 --out "$g\ens_maxmin\clip20_($($s[0])).wav" "$g\hp1\clip20_($($s[0])).wav" "$g\kim\clip20_($($s[0])).wav" "$g\inst3\clip20_($($s[0])).wav"
        }
        RunSep 'ens_maxmin' @('--ensemble', 'Kim_Vocal_2,UVR-MDX-NET-Inst_HQ_3,1_HP-UVR', '--algorithm', 'Max Spec/Min Spec', '--format', 'wav')
        foreach ($s in 'Vocals', 'Instrumental') { Cmp "ens_maxmin $s" "$g\ens_maxmin\clip20_($s).wav" "$o\ens_maxmin\clip20_($s).wav" }

        "=== ensemble Average/Average, PCM_24"
        foreach ($s in 'Vocals', 'Instrumental') {
            Py "$root\tools\golden\ensemble_reference.py" --algorithm Average --wav-type PCM_24 --out "$g\ens_avg\clip20_($s).wav" "$g\hp1\clip20_($s).wav" "$g\kim\clip20_($s).wav" "$g\inst3\clip20_($s).wav"
        }
        RunSep 'ens_avg' @('--ensemble', 'Kim_Vocal_2,UVR-MDX-NET-Inst_HQ_3,1_HP-UVR', '--algorithm', 'Average/Average', '--format', 'wav24', '--no-save-all')
        foreach ($s in 'Vocals', 'Instrumental') { Cmp "ens_avg $s" "$g\ens_avg\clip20_($s).wav" "$o\ens_avg\clip20_($s).wav" }

        "=== ensemble Min Spec/Max Spec waveforms, PCM_16"
        foreach ($s in @(@('Vocals', 'Min Spec'), @('Instrumental', 'Max Spec'))) {
            Py "$root\tools\golden\ensemble_reference.py" --algorithm $s[1] --wave --wav-type PCM_16 --out "$g\ens_wave\clip20_($($s[0])).wav" "$g\hp1\clip20_($($s[0])).wav" "$g\kim\clip20_($($s[0])).wav" "$g\inst3\clip20_($($s[0])).wav"
        }
        RunSep 'ens_wave' @('--ensemble', 'Kim_Vocal_2,UVR-MDX-NET-Inst_HQ_3,1_HP-UVR', '--algorithm', 'Min Spec/Max Spec', '--wave-ensemble', '--format', 'wav', '--no-save-all')
        foreach ($s in 'Vocals', 'Instrumental') { Cmp "ens_wave $s" "$g\ens_wave\clip20_($s).wav" "$o\ens_wave\clip20_($s).wav" }
    }

    if (Want 'secondary') {
        "=== secondary: Kim_Vocal_2 + mdx:1_HP-UVR@0.9"
        foreach ($s in 'Vocals', 'Instrumental') {
            Py "$root\tools\golden\ensemble_reference.py" --dual 0.9 --out "$g\sec\clip20_($s).wav" "$g\kim\clip20_($s).wav" "$g\hp1\clip20_($s).wav"
        }
        RunSep 'sec' @('--model', 'Kim_Vocal_2', '--secondary', 'mdx:voc-inst=1_HP-UVR@0.9', '--format', 'wav32f')
        foreach ($s in 'Vocals', 'Instrumental') { Cmp "secondary $s" "$g\sec\clip20_($s).wav" "$o\sec\clip20_($s).wav" }
    }

    if (Want 'deverb') {
        "=== deverb main vocals: Kim_Vocal_2 --deverb main"
        Py "$root\tools\golden\recipe_reference.py" denoiser --deverb --model "$vrm\UVR-DeEcho-DeReverb.pth" --input "$g\kim\clip20_(Vocals).wav" --out "$g\deverb"
        RunSep 'deverb' @('--model', 'Kim_Vocal_2', '--deverb', 'main', '--format', 'wav32f')
        Cmp 'deverb Vocals' "$g\kim\clip20_(Vocals).wav" "$o\deverb\clip20_(Vocals).wav"
        Cmp 'deverb deverbed' "$g\deverb\clip20_(Vocals)_deverbed.wav" "$o\deverb\clip20_(Vocals)_deverbed.wav"
        Cmp 'deverb reverb_only' "$g\deverb\clip20_(Vocals)_reverb_only.wav" "$o\deverb\clip20_(Vocals)_reverb_only.wav"
    }

    if (Want 'denoise') {
        "=== denoise model: Kim_Vocal_2 (Vocals: denoiser(source))"
        Py "$root\tools\golden\recipe_reference.py" denoiser --model "$vrm\UVR-DeNoise-Lite.pth" --input "$g\kim_dn\clip20_(Vocals).wav" --mix $clip --out "$g\dn_kim"
        RunSep 'dn_kim' @('--model', 'Kim_Vocal_2', '--denoise-model', '--format', 'wav32f')
        Cmp 'denoise Vocals' "$g\dn_kim\clip20_(Vocals)_denoised.wav" "$o\dn_kim\clip20_(Vocals).wav"
        Cmp 'denoise Instrumental' "$g\dn_kim\clip20_(Vocals)_rest.wav" "$o\dn_kim\clip20_(Instrumental).wav"
        "=== denoise model: UVR-MDX-NET-Inst_HQ_3 (Instrumental: mix - denoiser(mix - source))"
        Py "$root\tools\golden\recipe_reference.py" denoiser --model "$vrm\UVR-DeNoise-Lite.pth" --input "$g\inst3_dn\clip20_(Instrumental).wav" --rest-of $clip --mix $clip --out "$g\dn_inst3"
        RunSep 'dn_inst3' @('--model', 'UVR-MDX-NET-Inst_HQ_3', '--denoise-model', '--format', 'wav32f')
        Cmp 'denoise Instrumental' "$g\dn_inst3\clip20_(Instrumental)_denoised.wav" "$o\dn_inst3\clip20_(Instrumental).wav"
        Cmp 'denoise Vocals' "$g\dn_inst3\clip20_(Instrumental)_rest.wav" "$o\dn_inst3\clip20_(Vocals).wav"
    }

    if (Want 'split_bve') {
        "=== vocal split: Kim_Vocal_2 + UVR-BVE-4B_SN-44100-1 (VR, bv rebalance 0.9), save inst, PCM_24"
        $sd = "$g\split_bve"
        New-Item -ItemType Directory -Force $sd | Out-Null
        Py "$root\tools\golden\recipe_reference.py" rebalance --vocals "$g\kim\clip20_(Vocals).wav" --inst "$g\kim\clip20_(Instrumental).wav" --rate 0.9 --subtype PCM_24 --out "$sd\split_in.wav"
        Py "$root\tools\golden\vr_reference.py" --model "$vrm\UVR-BVE-4B_SN-44100-1.pth" --input "$sd\split_in.wav" --out "$sd\model"
        Py "$root\tools\golden\recipe_reference.py" split --vocals "$g\kim\clip20_(Vocals).wav" --inst "$g\kim\clip20_(Instrumental).wav" --primary "$sd\model\split_in_(Vocals).wav" --secondary "$sd\model\split_in_(Instrumental).wav" --primary-name backing_only --rebalance --save-inst --order primary-first --subtype PCM_24 --base clip20 --out $sd
        RunSep 'split_bve' @('--model', 'Kim_Vocal_2', '--vocal-split', 'UVR-BVE-4B_SN-44100-1', '--save-split-inst', '--format', 'wav24')
        foreach ($f in 'clip20_(Vocals_backing_only).wav', 'clip20_(Vocals_lead_only).wav', 'clip20_(Instrumental_with_backing_vocals).wav', 'clip20_(Instrumental_with_lead_vocals).wav') { Cmp "split_bve $f" "$sd\$f" "$o\split_bve\$f" }
    }

    if (Want 'split_kara') {
        "=== vocal split: Kim_Vocal_2 + UVR_MDXNET_KARA_2 (MDX-Net karaoke), save inst"
        $sd = "$g\split_kara"
        New-Item -ItemType Directory -Force $sd | Out-Null
        Py "$root\tools\golden\recipe_reference.py" rebalance --vocals "$g\kim\clip20_(Vocals).wav" --subtype FLOAT --out "$sd\split_in.wav"
        Py "$root\tools\golden\mdx_reference.py" --model "$mdx\UVR_MDXNET_KARA_2.onnx" --input "$sd\split_in.wav" --out "$sd\model"
        Py "$root\tools\golden\recipe_reference.py" split --vocals "$g\kim\clip20_(Vocals).wav" --inst "$g\kim\clip20_(Instrumental).wav" --primary "$sd\model\split_in_(Instrumental).wav" --secondary "$sd\model\split_in_(Vocals).wav" --primary-name backing_only --save-inst --order secondary-first --base clip20 --out $sd
        RunSep 'split_kara' @('--model', 'Kim_Vocal_2', '--vocal-split', 'UVR_MDXNET_KARA_2', '--save-split-inst', '--format', 'wav32f')
        foreach ($f in 'clip20_(Vocals_backing_only).wav', 'clip20_(Vocals_lead_only).wav', 'clip20_(Instrumental_with_backing_vocals).wav', 'clip20_(Instrumental_with_lead_vocals).wav') { Cmp "split_kara $f" "$sd\$f" "$o\split_kara\$f" }
    }
} finally {
    Remove-Item $lock -ErrorAction SilentlyContinue
}
"ALL DONE"
