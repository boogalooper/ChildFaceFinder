$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$ForceModels = $false
$ModelDir = Join-Path $Root 'models'
$PortraitPreferenceDir = Join-Path $ModelDir "portrait_preference"
$PortraitPreferenceModel = Join-Path $PortraitPreferenceDir "beauty_resnet.caffemodel"
$PortraitPreferenceProto = Join-Path $PortraitPreferenceDir "beauty_resnet.prototxt"
# Pin the archived HowCuteAmI source to the exact commit that introduced these
# model files. This prevents a moving branch from silently changing installer
# inputs. The installer also records SHA-256 values for the downloaded pair,
# and model_selftest writes them into the application model manifest.
$PortraitPreferenceSourceCommit = "e93ff99a3a3bf27694d6fa0b6d66dae5cb651d0c"
$PortraitPreferenceModelUrl = "https://raw.githubusercontent.com/asiryan/HowCuteAmI/$PortraitPreferenceSourceCommit/models/beauty_resnet.caffemodel"
$PortraitPreferenceProtoUrl = "https://raw.githubusercontent.com/asiryan/HowCuteAmI/$PortraitPreferenceSourceCommit/models/beauty_resnet.prototxt"

function Invoke-WindowsDownload {
    param(
        [Parameter(Mandatory = $true)][string]$Uri,
        [Parameter(Mandatory = $true)][string]$OutFile
    )

    $parent = Split-Path -Parent $OutFile
    if ($parent) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }

    # Invoke-WebRequest uses the Windows/.NET TLS stack and therefore honors
    # trusted roots installed by products such as Kaspersky HTTPS inspection.
    Invoke-WebRequest -Uri $Uri -OutFile $OutFile -UseBasicParsing -TimeoutSec 900
}

function Download-PortraitPreference {
    $modelOk = (Test-Path -LiteralPath $PortraitPreferenceModel -PathType Leaf) -and ((Get-Item $PortraitPreferenceModel).Length -gt 40000000)
    $protoOk = (Test-Path -LiteralPath $PortraitPreferenceProto -PathType Leaf) -and ((Get-Item $PortraitPreferenceProto).Length -gt 10000)
    if (-not $ForceModels -and $modelOk -and $protoOk) {
        Write-Host "Portrait preference model already present: $PortraitPreferenceDir"
        return
    }

    $stageDir = Join-Path $Root "runtime\downloads\portrait_preference_stage"
    $stageModel = Join-Path $stageDir "beauty_resnet.caffemodel"
    $stageProto = Join-Path $stageDir "beauty_resnet.prototxt"
    $backupDir = Join-Path $ModelDir "portrait_preference_backup"
    Remove-Item -Recurse -Force $stageDir -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force $backupDir -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force -Path $stageDir | Out-Null

    try {
        Write-Host "Downloading public HowCuteAmI ResNet-18 portrait preference model..."
        Invoke-WindowsDownload -Uri $PortraitPreferenceProtoUrl -OutFile $stageProto
        Invoke-WindowsDownload -Uri $PortraitPreferenceModelUrl -OutFile $stageModel

        if ((Get-Item $stageModel).Length -le 40000000) {
            throw "Downloaded portrait preference model is unexpectedly small or incomplete"
        }
        if ((Get-Item $stageProto).Length -le 10000) {
            throw "Downloaded portrait preference prototxt is unexpectedly small or incomplete"
        }

        $modelSha = (Get-FileHash -Algorithm SHA256 -Path $stageModel).Hash.ToLowerInvariant()
        $protoSha = (Get-FileHash -Algorithm SHA256 -Path $stageProto).Hash.ToLowerInvariant()
        $sourceIntegrity = [ordered]@{
            source_commit = $PortraitPreferenceSourceCommit
            files = [ordered]@{
                "beauty_resnet.caffemodel" = $modelSha
                "beauty_resnet.prototxt" = $protoSha
            }
        }
        $sourceIntegrity | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 (Join-Path $stageDir "source_integrity.json")
        Write-Host "  FBP source pinned to commit $PortraitPreferenceSourceCommit"
        Write-Host "  SHA-256 model: $modelSha"
        Write-Host "  SHA-256 proto: $protoSha"

        # Swap the complete two-file model directory only after both downloads
        # have passed validation. This keeps the previous working model intact
        # if the network fails or disk copy is interrupted.
        New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
        $hadOldDir = Test-Path -LiteralPath $PortraitPreferenceDir -PathType Container
        if ($hadOldDir) {
            Move-Item -LiteralPath $PortraitPreferenceDir -Destination $backupDir
        }
        try {
            Move-Item -LiteralPath $stageDir -Destination $PortraitPreferenceDir
        }
        catch {
            Remove-Item -Recurse -Force $PortraitPreferenceDir -ErrorAction SilentlyContinue
            if ($hadOldDir -and (Test-Path -LiteralPath $backupDir -PathType Container)) {
                Move-Item -LiteralPath $backupDir -Destination $PortraitPreferenceDir
            }
            throw
        }
        Remove-Item -Recurse -Force $backupDir -ErrorAction SilentlyContinue
        Write-Host "Portrait preference model installed: $PortraitPreferenceDir"
    }
    finally {
        Remove-Item -Recurse -Force $stageDir -ErrorAction SilentlyContinue
        if ((Test-Path -LiteralPath $PortraitPreferenceDir -PathType Container) -and
            (Test-Path -LiteralPath $backupDir -PathType Container)) {
            Remove-Item -Recurse -Force $backupDir -ErrorAction SilentlyContinue
        }
    }
}


Download-PortraitPreference
