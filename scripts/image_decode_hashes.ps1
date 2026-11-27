param(
    [Parameter(Mandatory=$true)][string]$Root,
    [Parameter(Mandatory=$true)][string]$OutCsv
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$extensions = @('.jpg', '.jpeg', '.png', '.bmp', '.webp')
$rows = [System.Collections.Generic.List[object]]::new()
Get-ChildItem -LiteralPath $Root -Directory | Where-Object { $_.Name -in @('train', 'valid', 'test') } | ForEach-Object {
    $split = $_.Name
    $imageRoot = Join-Path $_.FullName 'images'
    if (-not (Test-Path -LiteralPath $imageRoot)) { return }
    Get-ChildItem -LiteralPath $imageRoot -File -Recurse | Where-Object { $extensions -contains $_.Extension.ToLowerInvariant() } | ForEach-Object {
        $path = $_.FullName
        try {
            $source = [System.Drawing.Image]::FromFile($path)
            try {
                $width, $height = $source.Width, $source.Height
                $small = [System.Drawing.Bitmap]::new(9, 8)
                try {
                    $graphics = [System.Drawing.Graphics]::FromImage($small)
                    try {
                        $graphics.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
                        $graphics.DrawImage($source, 0, 0, 9, 8)
                    } finally { $graphics.Dispose() }
                    $gray = [int[]]::new(72)
                    for ($y = 0; $y -lt 8; $y++) {
                        for ($x = 0; $x -lt 9; $x++) {
                            $pixel = $small.GetPixel($x, $y)
                            $gray[$y * 9 + $x] = [int](299 * $pixel.R + 587 * $pixel.G + 114 * $pixel.B)
                        }
                    }
                    $bits = [System.Text.StringBuilder]::new(64)
                    for ($y = 0; $y -lt 8; $y++) {
                        for ($x = 0; $x -lt 8; $x++) {
                            [void]$bits.Append($(if ($gray[$y * 9 + $x] -gt $gray[$y * 9 + $x + 1]) { '1' } else { '0' }))
                        }
                    }
                    $rows.Add([pscustomobject]@{ path = $path; split = $split; width = $width; height = $height; dhash = $bits.ToString(); decode_error = '' })
                } finally { $small.Dispose() }
            } finally { $source.Dispose() }
        } catch {
            $rows.Add([pscustomobject]@{ path = $path; split = $split; width = ''; height = ''; dhash = ''; decode_error = $_.Exception.Message })
        }
    }
}
$parent = Split-Path -Parent $OutCsv
if ($parent) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
$rows | Export-Csv -LiteralPath $OutCsv -NoTypeInformation -Encoding utf8
Write-Output "Decoded $($rows.Count) image files; failures $(($rows | Where-Object decode_error).Count); wrote $OutCsv"
