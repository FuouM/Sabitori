# Regenerates src-tauri/icons from the logo: every size from sabitori-icon.svg (npx tauri icon), then the small
# ones from the simplified marks, whose gaps stay visible: 16 and 24 px from sabitori-tiny.svg, 30-48 px from
# sabitori-small.svg. icon.ico gets 16, 24 (tiny), 32, 48 (small), 64 and 256 px (full), each a PNG entry.
#   .\assets\logo\build-icons.ps1
$ErrorActionPreference = "Stop"
$root = Resolve-Path "$PSScriptRoot\..\.."
$icons = Join-Path $root "src-tauri\icons"
$tmp = Join-Path $root "target\icons-tmp"
Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue

function Render([string]$svg, [string]$out, [string]$sizes) {
    $args_ = @("tauri", "icon", (Join-Path $PSScriptRoot $svg), "-o", $out)
    if ($sizes) { $args_ += @("-p", $sizes) }
    & cmd.exe /c "npx $($args_ -join ' ') > nul 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "tauri icon $svg failed" }
}

Push-Location $root
try {
    Render "sabitori-icon.svg" $icons ""
    Remove-Item -Recurse -Force (Join-Path $icons "android"), (Join-Path $icons "ios") -ErrorAction SilentlyContinue
    Render "sabitori-tiny.svg" "$tmp\tiny" "16,24"
    Render "sabitori-small.svg" "$tmp\small" "30,32,44,48"
    Render "sabitori-icon.svg" "$tmp\full" "64,256"
    Copy-Item "$tmp\small\32x32.png" "$icons\32x32.png" -Force
    Copy-Item "$tmp\small\30x30.png" "$icons\Square30x30Logo.png" -Force
    Copy-Item "$tmp\small\44x44.png" "$icons\Square44x44Logo.png" -Force

    # ICO: header, one 16-byte directory entry per image, then the PNG files as they are.
    $entries = @("$tmp\tiny\16x16.png", "$tmp\tiny\24x24.png", "$tmp\small\32x32.png", "$tmp\small\48x48.png",
        "$tmp\full\64x64.png", "$tmp\full\256x256.png")
    $images = $entries | ForEach-Object { , [IO.File]::ReadAllBytes($_) }
    $ms = New-Object IO.MemoryStream
    $w = New-Object IO.BinaryWriter $ms
    $w.Write([uint16]0); $w.Write([uint16]1); $w.Write([uint16]$images.Count)
    $offset = 6 + 16 * $images.Count
    foreach ($png in $images) {
        # PNG IHDR width and height, big-endian at bytes 16 and 20; 256 is written as 0.
        $px = ($png[18] -shl 8) -bor $png[19]
        $side = if ($px -ge 256) { 0 } else { $px }
        $w.Write([byte]$side); $w.Write([byte]$side); $w.Write([byte]0); $w.Write([byte]0)
        $w.Write([uint16]1); $w.Write([uint16]32); $w.Write([uint32]$png.Length); $w.Write([uint32]$offset)
        $offset += $png.Length
    }
    foreach ($png in $images) { $w.Write($png) }
    [IO.File]::WriteAllBytes((Join-Path $icons "icon.ico"), $ms.ToArray())
    "icons written to $icons"
}
finally {
    Pop-Location
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
