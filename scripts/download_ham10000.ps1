# -------------------------------------------------------------
# download_ham10000.ps1
# Downloads the HAM10000 dermoscopic image dataset and metadata.
# -------------------------------------------------------------
$ErrorActionPreference = 'Stop'

# ---- Helper: simple retry wrapper ---------------------------------
function Invoke-WithRetry {
    param(
        [string]$Url,
        [string]$OutPath,
        [int]$MaxAttempts = 3,
        [int]$DelaySec = 5
    )
    $attempt = 0
    while ($attempt -lt $MaxAttempts) {
        $attempt++
        try {
            Write-Host "Downloading $Url (attempt $attempt)…"
            Invoke-WebRequest -Uri $Url -OutFile $OutPath -UseBasicParsing -TimeoutSec 60
            Write-Host "✅ Saved to $OutPath"
            return $true
        }
        catch {
            # <<< FIXED LINE <<< -------------------------------------------------
            Write-Warning "Failed attempt ${attempt}: $_"
            # --------------------------------------------------------------------
            if ($attempt -lt $MaxAttempts) {
                Write-Host "Waiting $DelaySec seconds before retry…"
                Start-Sleep -Seconds $DelaySec
            }
            else {
                Write-Error "All $MaxAttempts attempts failed for $Url"
                return $false
            }
        }
    }
}

# ---- Paths -------------------------------------------------------
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$rawDir = Join-Path $projectRoot 'data\raw'
$imagesDir = Join-Path $rawDir 'images'
New-Item -ItemType Directory -Force -Path $rawDir    | Out-Null
New-Item -ItemType Directory -Force -Path $imagesDir | Out-Null

# ---- Current Zenodo record (stable URLs) -------------------------
# These URLs point to the *latest* public record for HAM10000.
$zipUrls = @(
    'https://zenodo.org/record/6553105/files/HAM10000_images_part_1.zip?download=1',
    'https://zenodo.org/record/6553105/files/HAM10000_images_part_2.zip?download=1'
)
$csvUrl = 'https://zenodo.org/record/6553105/files/HAM10000_metadata.csv?download=1'

# ---- Download the two zip parts ------------------------------------
foreach ($url in $zipUrls) {
    $fileName = Split-Path $url -Leaf
    $zipPath = Join-Path $rawDir $fileName

    if (-Not (Test-Path $zipPath)) {
        $ok = Invoke-WithRetry -Url $url -OutPath $zipPath
        if (-Not $ok) { exit 1 }
    }
    else {
        Write-Host "File already exists, skipping: $zipPath"
    }

    # Extract the zip directly into the images folder
    Write-Host "Extracting $zipPath → $imagesDir ..."
    try {
        Expand-Archive -LiteralPath $zipPath -DestinationPath $imagesDir -Force
        Write-Host "✅ Extraction complete."
    }
    catch {
        Write-Error "Failed to extract $zipPath : $_"
        exit 1
    }
}

# ---- Download the metadata CSV ------------------------------------
$csvPath = Join-Path $rawDir 'metadata.csv'
if (-Not (Test-Path $csvPath)) {
    $ok = Invoke-WithRetry -Url $csvUrl -OutPath $csvPath
    if (-Not $ok) { exit 1 }
}
else {
    Write-Host "Metadata CSV already exists, skipping download."
}

Write-Host "`nAll done. Data is under $rawDir"