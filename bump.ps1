# Bumps Sabitori's version and/or the yojin tag it pins, then refreshes Cargo.lock.
#   .\bump.ps1 -Version 0.2.0               # Cargo.toml, package.json, package-lock.json, tauri.conf.json
#   .\bump.ps1 -Yojin 0.1.2                 # yojin and yojin-build tags in Cargo.toml (the yojin tag must be pushed)
#   .\bump.ps1 -Version 0.2.0 -Yojin 0.1.2
# Every edit is checked before any file is written. Commit, then tag v<Version> and push the tag to start the
# release workflow.
param([string]$Version, [string]$Yojin)
$ErrorActionPreference = "Stop"
if (-not $Version -and -not $Yojin) { throw "pass -Version and/or -Yojin" }
foreach ($v in @($Version, $Yojin) | Where-Object { $_ }) {
    if ($v -notmatch '^\d+\.\d+\.\d+$') { throw "not a version (X.Y.Z): $v" }
}

# file -> new text; each edit must match exactly $count times.
$texts = [ordered]@{}
function Edit([string]$file, [string]$pattern, [string]$value, [int]$count = 1) {
    if (-not $texts.Contains($file)) { $texts[$file] = [IO.File]::ReadAllText((Join-Path $PSScriptRoot $file)) }
    $found = ([regex]::Matches($texts[$file], $pattern)).Count
    if ($found -ne $count) { throw "${file}: expected $count match(es) of $pattern, found $found; nothing written" }
    $texts[$file] = [regex]::Replace($texts[$file], $pattern, $value)
}

# Top-level "version" keys of the JSON files: two-space indent.
$topVersion = '(?m)(?<=^  "version": ")[^"]+'
if ($Version) {
    Edit "Cargo.toml" '(?m)(?<=^\[workspace\.package\]\r?\nversion = ")[^"]+' $Version
    Edit "package.json" $topVersion $Version
    Edit "package-lock.json" $topVersion $Version
    Edit "package-lock.json" '(?<="": \{\s*"name": "sabitori",\s*"version": ")[^"]+' $Version
    Edit "src-tauri\tauri.conf.json" $topVersion $Version
}
if ($Yojin) {
    Edit "Cargo.toml" '(?m)(?<=^yojin(-build)? = \{ git = "https://github.com/FuouM/yojin", tag = "v)[^"]+' $Yojin 2
}
$utf8 = New-Object Text.UTF8Encoding $false
foreach ($file in $texts.Keys) {
    [IO.File]::WriteAllText((Join-Path $PSScriptRoot $file), $texts[$file], $utf8)
    "updated $file"
}

. (Join-Path $PSScriptRoot "env.ps1") | Out-Null
Push-Location $PSScriptRoot
try {
    & "$env:CARGO_HOME\bin\cargo.exe" update --workspace
    if ($LASTEXITCODE -ne 0) { throw "cargo update failed" }
} finally { Pop-Location }
