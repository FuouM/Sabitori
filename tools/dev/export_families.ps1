# Converter refactor proof: one export per family into .scratch/<Out>, heavy.lock held per export.
# Compare two runs with tools\dev\export_hashes.py <a> <b>.
# -Tools: converter directory (tools, or a pre-refactor copy such as .scratch\tools_before).
# SABITORI_UVR_DIR comes from the caller's environment.
param([Parameter(Mandatory)][string]$Out, [string]$Tools = "tools")
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$env:PYTHONWARNINGS = 'ignore'
$py = "tools\.venv\Scripts\python.exe"
$dir = ".scratch\$Out"
$lock = ".scratch\heavy.lock"
$jobs = @(
    @("convert.py", "deverb_bs_roformer_8_256dim_8depth.ckpt"),
    @("convert.py", "becruily_guitar.ckpt"),
    @("convert.py", "model_scnet_ep_36_sdr_10.0891.ckpt"),
    @("convert.py", "MDX23C_D1581.ckpt"),
    @("convert.py", "model_bandit_plus_dnr_sdr_11.47.ckpt"),
    @("convert_vr.py", "UVR-DeNoise-Lite.pth"),
    @("convert_apollo.py", "Default_Model.bin")
)
foreach ($j in $jobs) {
    while (Test-Path $lock) { Start-Sleep -Seconds 5 }
    "Sabiconv" | Out-File -Encoding ascii $lock
    try {
        "[export] $($j[1]) $(Get-Date -Format HH:mm:ss)"
        & $py (Join-Path $Tools $j[0]) --model $j[1] --out $dir --force
        "[export] $($j[1]) exit $LASTEXITCODE"
    } finally {
        Remove-Item -Force $lock -ErrorAction SilentlyContinue
    }
}
