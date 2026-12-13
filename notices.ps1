# Writes THIRD-PARTY-NOTICES.txt for the portable release: the runtime libraries shipped next to the executables
# (their own license files: download_ort.ps1 saves them to runtime-licenses\, package.ps1 copies them to licenses\),
# the code ported into Sabitori, every Rust crate compiled into sabitori.exe and sabitori-cli.exe (cargo metadata,
# normal dependencies on x86_64-pc-windows-msvc) and every JavaScript package bundled into the UI (package-lock.json
# without dev dependencies). License texts are taken from each package; a package that ships none gets the SPDX
# text of each license it declares (licenses\spdx). Identical texts are printed once.
#   .\notices.ps1 -Out release\Sabitori\THIRD-PARTY-NOTICES.txt [-Runtime DIR]
#   .\notices.ps1 -Fetch      re-downloads licenses\ported and licenses\spdx from the URLs below
param([string]$Out, [string]$Runtime = $PSScriptRoot, [switch]$Fetch)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

# Code ported from these projects (or compiled in, for libsamplerate). Text: licenses\ported\<File>, or Path.
$ported = @(
    # v5.6's README declares MIT; its LICENSE file was removed in Dec 2022, so the text is the last one published.
    @{ Name = "Ultimate Vocal Remover GUI v5.6"; Url = "https://github.com/Anjok07/ultimatevocalremovergui"; License = "MIT"
        Use = "separation pipelines (MDX-Net, MDX-C, VR Architecture, Apollo), ensembles and post-processing, ported from its Python sources"
        File = "ultimatevocalremovergui.txt"; Source = "https://raw.githubusercontent.com/Anjok07/ultimatevocalremovergui/ca61edf1c/LICENSE" },
    @{ Name = "vocal-remover"; Url = "https://github.com/tsurumeso/vocal-remover"; License = "MIT"
        Use = "VR Architecture spectrogram code (through UVR's lib_v5)"
        File = "vocal-remover.txt"; Source = "https://raw.githubusercontent.com/tsurumeso/vocal-remover/master/LICENSE" },
    @{ Name = "resampy 0.2.2"; Url = "https://github.com/bmcfee/resampy"; License = "ISC"
        Use = "Kaiser-windowed sinc resampling (kaiser_best, kaiser_fast)"
        File = "resampy.txt"; Source = "https://raw.githubusercontent.com/bmcfee/resampy/0.2.2/LICENSE" },
    @{ Name = "librosa 0.9.2"; Url = "https://github.com/librosa/librosa"; License = "ISC"
        Use = "audio loading, resampling and spectrogram conventions UVR relies on"
        File = "librosa.txt"; Source = "https://raw.githubusercontent.com/librosa/librosa/0.9.2/LICENSE.md" },
    @{ Name = "SciPy"; Url = "https://github.com/scipy/scipy"; License = "BSD-3-Clause"
        Use = "resample_poly (polyphase resampling) and its Kaiser FIR design"
        File = "scipy.txt"; Source = "https://raw.githubusercontent.com/scipy/scipy/main/LICENSE.txt" },
    @{ Name = "libsamplerate 0.1.9"; Url = "https://github.com/libsndfile/libsamplerate"; License = "BSD-2-Clause"
        Use = "compiled in (crates\sabitori-core\vendor): sinc resampling for VR band recombination"
        Path = "crates\sabitori-core\vendor\libsamplerate-0.1.9\COPYING" }
)
# Licenses a shipped package may use, in order of preference: of "A OR B" the notices print the earlier one
# (cargo-about's `accepted`). A package whose expression this list cannot satisfy fails the generation.
$accepted = "MIT", "Apache-2.0", "ISC", "BSD-3-Clause", "BSD-2-Clause", "Zlib", "0BSD", "MIT-0", "CC0-1.0", "Unlicense",
    "Unicode-3.0", "CDLA-Permissive-2.0", "MPL-2.0", "LGPL-3.0"
# SPDX texts for packages that ship no license file.
$spdx = "Apache-2.0", "BSD-3-Clause", "MIT", "MPL-2.0"
# License file names that name one license (LICENSE-MIT, license-apache-2.0, LICENSE.BSD-3-Clause, ...): suffix
# after LICENSE/COPYING, lowercased without .md/.txt -> SPDX id. A file naming a license the package's choice
# leaves out is skipped; other files (LICENSE, COPYING, NOTICE, LICENSE-BoringSSL, ...) are always kept.
$fileLicenses = @{
    "mit" = "MIT"; "apache" = "Apache-2.0"; "apache-2.0" = "Apache-2.0"; "apache2" = "Apache-2.0"; "zlib" = "Zlib"; "isc" = "ISC"
    "bsd-3-clause" = "BSD-3-Clause"; "0bsd" = "0BSD"; "unicode" = "Unicode-3.0"; "unlicense" = "Unlicense"
}
# License files a package keeps below its root (the C library a -sys crate builds).
$extra = @{ "mp3lame-sys" = "lame-*\COPYING" }
# The runtime libraries: DLL, the folder download_ort.ps1 saved its license files in.
$libraries = @(
    @{ Name = "ONNX Runtime (DirectML build)"; Dll = "onnxruntime.dll"; Dir = "onnxruntime"; License = "MIT" },
    @{ Name = "DirectML"; Dll = "DirectML.dll"; Dir = "DirectML"; License = "Microsoft Software License Terms (redistributable)" },
    @{ Name = "ONNX Runtime WebGPU plugin EP (includes Dawn)"; Dll = "onnxruntime_providers_webgpu.dll"; Dir = "onnxruntime_providers_webgpu"; License = "MIT" },
    @{ Name = "DirectX Shader Compiler"; Dll = "dxcompiler.dll"; Dir = "dxcompiler"; License = "NCSA (University of Illinois/NCSA) and others" },
    @{ Name = "Vulkan loader (LunarG Vulkan Runtime)"; Dll = "vulkan-1.dll"; Dir = "vulkan-1"; License = "Apache-2.0 and MIT" }
)

$utf8 = New-Object Text.UTF8Encoding $false

if ($Fetch) {
    foreach ($p in $ported | Where-Object { $_.Source }) {
        $dest = Join-Path $root "licenses\ported\$($p.File)"
        New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
        curl.exe -fsSL -o $dest $p.Source
        if ($LASTEXITCODE -ne 0) { throw "download failed: $($p.Source)" }
        "fetched $dest"
    }
    foreach ($id in $spdx) {
        $dest = Join-Path $root "licenses\spdx\$id.txt"
        New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
        curl.exe -fsSL -o $dest "https://raw.githubusercontent.com/spdx/license-list-data/main/text/$id.txt"
        if ($LASTEXITCODE -ne 0) { throw "download failed: SPDX $id" }
        "fetched $dest"
    }
    return
}
if (-not $Out) { throw "pass -Out FILE (or -Fetch)" }

function ConvertFrom-BigJson([string]$text) {
    if ($PSVersionTable.PSVersion.Major -ge 6) { return , ($text | ConvertFrom-Json -AsHashtable) }
    # Windows PowerShell's ConvertFrom-Json stops at 2 MB.
    Add-Type -AssemblyName System.Web.Extensions
    $serializer = New-Object Web.Script.Serialization.JavaScriptSerializer
    $serializer.MaxJsonLength = [int]::MaxValue
    $serializer.RecursionLimit = 1000
    return , $serializer.DeserializeObject($text)
}

# Ordinal sort by $key (culture sorting differs between Windows PowerShell and PowerShell 7).
function Sort-Ordinal($items, [scriptblock]$key = { $_ }) {
    $list = New-Object Collections.Generic.List[object]
    foreach ($i in $items) { $list.Add([pscustomobject]@{ Key = [string](ForEach-Object -InputObject $i -Process $key); Item = $i }) }
    $list.Sort([Comparison[object]] { param($a, $b) [string]::CompareOrdinal($a.Key, $b.Key) })
    foreach ($e in $list) { $e.Item }
}

# Normalized text -> @{ Id; Text; Users }; ids in order of first use.
$texts = [ordered]@{}
function Add-Text([string]$text, [string]$user) {
    $key = ($text -replace '\s+', ' ').Trim()
    if (-not $texts.Contains($key)) { $texts[$key] = @{ Id = "T$($texts.Count + 1)"; Text = $text.Trim(); Users = New-Object Collections.Generic.List[string] } }
    $texts[$key].Users.Add($user)
    return $texts[$key].Id
}

# License files at a package's root (a real text, not an SPDX pointer such as LICENSE.spdx).
function Get-LicenseFiles([string]$dir) {
    Sort-Ordinal (Get-ChildItem -LiteralPath $dir -File | Where-Object { $_.Name -match '^(LICEN[CS]E|COPYING|COPYRIGHT|NOTICE|UNLICENSE)' -and $_.Extension -ne ".spdx" } |
            ForEach-Object { $_.FullName })
}

# The accepted licenses that satisfy an SPDX expression ("/" is the old spelling of OR; "X WITH exception"
# counts as X): AND takes every operand, OR the operand whose least preferred license is the most preferred.
# $null when the expression cannot be satisfied.
function Select-Licenses([string]$expression) {
    $script:tokens = @([regex]::Matches($expression, '\(|\)|/|[^\s()/]+') | ForEach-Object { $_.Value })
    $script:at = 0
    $choice = Read-Or
    if ($script:at -ne $script:tokens.Count) { throw "cannot parse license expression '$expression'" }
    return $choice
}
function Read-Or {
    $best = Read-And
    while ($script:at -lt $script:tokens.Count -and ($script:tokens[$script:at] -eq "OR" -or $script:tokens[$script:at] -eq "/")) {
        $script:at++
        $next = Read-And
        if ($null -eq $best -or ($null -ne $next -and (Get-Rank $next) -lt (Get-Rank $best))) { $best = $next }
    }
    return $best
}
function Read-And {
    $all = Read-Atom
    while ($script:at -lt $script:tokens.Count -and $script:tokens[$script:at] -eq "AND") {
        $script:at++
        $next = Read-Atom
        $all = if ($null -eq $all -or $null -eq $next) { $null } else { @($all) + @($next) | Select-Object -Unique }
    }
    return $all
}
function Read-Atom {
    $t = $script:tokens[$script:at++]
    if ($t -eq "(") {
        $inner = Read-Or
        if ($script:tokens[$script:at++] -ne ")") { throw "unbalanced license expression" }
        return $inner
    }
    if ($script:at -lt $script:tokens.Count -and $script:tokens[$script:at] -eq "WITH") { $script:at += 2 }
    if ($accepted -contains $t) { return , @($t) }
    return $null
}
# The preference of a set of licenses: the position of its least preferred one.
function Get-Rank($ids) { ($ids | ForEach-Object { [array]::IndexOf($accepted, $_) } | Measure-Object -Maximum).Maximum }

# The license a file's name names, or $null for a general name.
function Get-FileLicense([string]$path) {
    $name = [IO.Path]::GetFileName($path).ToLowerInvariant() -replace '\.(md|txt)$', ''
    if ($name -eq "unlicense") { return "Unlicense" }
    $suffix = $name -replace '^(licen[cs]e|copying)[-_.]?', ''
    if ($fileLicenses.Contains($suffix)) { return $fileLicenses[$suffix] }
    return $null
}

# The package line's license part: its expression, the accepted licenses chosen from it when that is a choice,
# and the ids of the texts: its own license files for those licenses, else their SPDX texts (marked).
function Get-Texts([string[]]$files, [string]$expression, [string]$user) {
    if (-not $expression) { throw "$user declares no license" }
    $chosen = @(Select-Licenses $expression)
    if (-not $chosen.Count -or $null -eq $chosen[0]) { throw "${user}: '$expression' has no license in `$accepted" }
    $label = if ($expression -match '\bOR\b|/') { "$expression -> $($chosen -join ' AND ')" } else { $expression }
    $ids = @()
    $own = @($files | Where-Object { $_ } | Where-Object { $l = Get-FileLicense $_; $null -eq $l -or $chosen -contains $l })
    if ($own.Count) {
        foreach ($f in $own) { $ids += Add-Text ([IO.File]::ReadAllText($f)) $user }
        return "$label  [$($ids -join ', ')]"
    }
    foreach ($id in $chosen) {
        $f = Join-Path $root "licenses\spdx\$id.txt"
        if (-not (Test-Path $f)) { throw "$user ships no license file and licenses\spdx\$id.txt is missing: add $id to `$spdx and run .\notices.ps1 -Fetch" }
        $ids += Add-Text ([IO.File]::ReadAllText($f)) $user
    }
    return "$label  [$($ids -join ', ')] (standard text: the package ships no license file)"
}

$version = (Get-Content (Join-Path $root "src-tauri\tauri.conf.json") -Raw | ConvertFrom-Json).version
$lines = New-Object Collections.Generic.List[string]
function Line([string]$s = "") { $lines.Add($s) }

Line "Sabitori ${version}: third-party notices"
Line "======================================"
Line
Line "Sabitori is licensed under the GNU Affero General Public License v3.0 only (LICENSE);"
Line "source code: https://github.com/FuouM/Sabitori. It ships, includes or is derived from the"
Line "software below, each under its own license. License texts follow in the last section;"
Line "[T1], [T2], ... refer to them. Models are not part of this download: each model's author"
Line "and license are listed where it is downloaded (https://huggingface.co/FuouM/Sabitori_UVR)."
Line
Line "The MPL-2.0 and LGPL crates below are used unmodified; their source code is at"
Line "https://crates.io/crates/<name>/<version>. Sabitori's own source, to rebuild it with a"
Line "modified version of any of them, is at the address above."
Line

Line "1. Runtime libraries (DLLs next to the executables)"
Line "---------------------------------------------------"
Line "Their license files and third-party notices, as published with each library, are in licenses\<folder>\."
Line
foreach ($l in $libraries) {
    $dll = Join-Path $Runtime $l.Dll
    $dir = Join-Path $Runtime "runtime-licenses\$($l.Dir)"
    if (-not (Test-Path $dll)) { throw "$dll missing: run ..\yojin\download_ort.ps1 -Dest ." }
    if (-not (Get-ChildItem $dir -File -ErrorAction SilentlyContinue)) { throw "no license files in ${dir}: run ..\yojin\download_ort.ps1 -Dest ." }
    $v = (Get-Item $dll).VersionInfo.ProductVersion
    Line "$($l.Name) $v"
    Line "  $($l.Dll); license: $($l.License); licenses\$($l.Dir)\"
}
Line "Microsoft Visual C++ Redistributable (msvcp140*.dll, vcruntime140*.dll)"
Line "  redistributed app-locally under the Microsoft Visual Studio license terms (https://visualstudio.microsoft.com/license-terms/)."
Line

Line "2. Code ported into Sabitori"
Line "----------------------------"
foreach ($p in $ported) {
    $file = if ($p.Path) { Join-Path $root $p.Path } else { Join-Path $root "licenses\ported\$($p.File)" }
    if (-not (Test-Path $file)) { throw "$file missing: run .\notices.ps1 -Fetch" }
    $id = Add-Text ([IO.File]::ReadAllText($file)) $p.Name
    Line "$($p.Name) ($($p.License)) [$id]"
    Line "  $($p.Use); $($p.Url)"
}
Line

# Rust crates: normal dependencies of the two executables.
. (Join-Path $root "env.ps1") | Out-Null
Push-Location $root
try {
    $json = & "$env:CARGO_HOME\bin\cargo.exe" metadata --format-version 1 --locked --filter-platform x86_64-pc-windows-msvc --features tauri/custom-protocol | Out-String
    if ($LASTEXITCODE -ne 0) { throw "cargo metadata failed" }
} finally { Pop-Location }
$meta = ConvertFrom-BigJson $json
$packages = @{}
foreach ($p in $meta.packages) { $packages[$p.id] = $p }
$nodes = @{}
foreach ($n in $meta.resolve.nodes) { $nodes[$n.id] = $n }
$workspace = @{}
foreach ($id in $meta.workspace_members) { $workspace[$id] = $true }
$seen = @{}
$stack = New-Object Collections.Generic.Stack[string]
foreach ($p in $meta.packages) { if ($p.name -eq "sabitori" -or $p.name -eq "sabitori-cli") { $stack.Push($p.id) } }
while ($stack.Count) {
    $id = $stack.Pop()
    if ($seen.Contains($id)) { continue }
    $seen[$id] = $true
    foreach ($d in $nodes[$id].deps) {
        if (@($d.dep_kinds | Where-Object { $null -eq $_.kind }).Count) { $stack.Push($d.pkg) }
    }
}
$crates = @(Sort-Ordinal ($seen.Keys | Where-Object { -not $workspace.Contains($_) } | ForEach-Object { $packages[$_] }) { "$($_.name) $($_.version)" })

Line "3. Rust crates (compiled into sabitori.exe and sabitori-cli.exe)"
Line "----------------------------------------------------------------"
foreach ($c in $crates) {
    $user = "$($c.name) $($c.version)"
    $dir = Split-Path $c.manifest_path
    $files = @(Get-LicenseFiles $dir)
    if ($c.license_file) { $files += (Join-Path $dir $c.license_file) }
    if ($extra.Contains($c.name)) { $files += @(Get-ChildItem (Join-Path $dir $extra[$c.name]) -File | ForEach-Object { $_.FullName }) }
    # A crate inside a git checkout (a workspace member) keeps its license at the checkout root (.cargo-ok).
    $up = $dir
    while (-not $files -and -not (Test-Path (Join-Path $up ".cargo-ok")) -and (Split-Path $up)) {
        $up = Split-Path $up
        $files = @(Get-LicenseFiles $up)
    }
    $files = @(Sort-Ordinal ($files | Select-Object -Unique))
    Line ("{0,-44} {1}" -f $user, (Get-Texts $files $c.license $user))
}
Line

# JavaScript packages bundled by Vite: package-lock.json entries that are not dev dependencies.
$lock = ConvertFrom-BigJson ([IO.File]::ReadAllText((Join-Path $root "package-lock.json")))
Line "4. JavaScript packages (bundled into the app's interface)"
Line "--------------------------------------------------------"
foreach ($key in (Sort-Ordinal @($lock.packages.Keys))) {
    $p = $lock.packages[$key]
    if (-not $key -or $p.dev) { continue }
    $dir = Join-Path $root $key
    if (-not (Test-Path $dir)) { throw "$dir missing: run npm ci" }
    $name = $key -replace '^.*node_modules/', ''
    $user = "$name $($p.version)"
    Line ("{0,-44} {1}" -f $user, (Get-Texts @(Get-LicenseFiles $dir) $p.license $user))
}
Line

Line "5. License texts"
Line "----------------"
foreach ($t in $texts.Values) {
    Line
    Line ("=" * 78)
    # The users, wrapped at 78 columns.
    $row = "[$($t.Id)]"
    foreach ($u in ($t.Users | Select-Object -Unique)) {
        if ($row.Length + $u.Length + 2 -gt 78) { Line "$row,"; $row = " " * ($t.Id.Length + 2) + " $u" }
        elseif ($row.EndsWith("]")) { $row += " $u" }
        else { $row += ", $u" }
    }
    Line $row
    Line ("=" * 78)
    Line
    foreach ($l in ($t.Text -split '\r?\n')) { Line $l }
}

$path = if ([IO.Path]::IsPathRooted($Out)) { $Out } else { Join-Path (Get-Location) $Out }
[IO.File]::WriteAllText($path, (($lines -join "`r`n") + "`r`n"), $utf8)
"wrote $path ($($crates.Count) crates, $($texts.Count) distinct license texts)"
