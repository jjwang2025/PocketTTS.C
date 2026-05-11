param(
    [string]$OnnxRuntimeVersion = "1.23.1",
    [string]$ModelRepo = "KevinAHM/pocket-tts-onnx-export"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Ensure-Directory {
    param([string]$Path)

    if (!(Test-Path $Path)) {
        New-Item -ItemType Directory -Path $Path | Out-Null
    }
}

function Assert-Path {
    param(
        [string]$Path,
        [string]$Message
    )

    if (!(Test-Path $Path)) {
        throw $Message
    }
}

$thirdPartyDir = Join-Path $repoRoot "third_party"
$runtimeRoot = Join-Path $thirdPartyDir "onnxruntime"
$nupkgPath = Join-Path $thirdPartyDir "onnxruntime.nupkg"
$zipPath = Join-Path $thirdPartyDir "onnxruntime.zip"
$assetsDir = Join-Path $repoRoot "assets"
$onnxDir = Join-Path $assetsDir "onnx"
$voicesDir = Join-Path $assetsDir "voices"
$configDir = Join-Path $assetsDir "config"
$manifestPath = Join-Path $configDir "runtime_manifest.json"
$defaultVoicePath = Join-Path $voicesDir "default.safetensors"

Ensure-Directory $thirdPartyDir
Ensure-Directory $onnxDir
Ensure-Directory $voicesDir
Ensure-Directory $configDir

$runtimeHeader = Join-Path $runtimeRoot "build\native\include\onnxruntime_cxx_api.h"
$runtimeLib = Join-Path $runtimeRoot "runtimes\win-x64\native\onnxruntime.lib"

if (!(Test-Path $runtimeHeader) -or !(Test-Path $runtimeLib)) {
    $runtimeUrl = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$OnnxRuntimeVersion/microsoft.ml.onnxruntime.$OnnxRuntimeVersion.nupkg"
    if (!(Test-Path $nupkgPath)) {
        Invoke-WebRequest -Uri $runtimeUrl -OutFile $nupkgPath
    }

    Copy-Item $nupkgPath $zipPath -Force
    Expand-Archive -Path $zipPath -DestinationPath $runtimeRoot -Force
}

Assert-Path $runtimeHeader "Missing ONNX Runtime headers under $runtimeRoot"
Assert-Path $runtimeLib "Missing ONNX Runtime import library under $runtimeRoot"

if (!(Test-Path $manifestPath)) {
    Write-Warning "Missing $manifestPath"
    Write-Host "Run scripts/export-onnx.py to generate runtime assets locally, or place a prepared runtime asset bundle under assets/config, assets/onnx, and assets/voices."
    Write-Host "Use assets/config/runtime_manifest.example.json as the path layout reference."
    if ($ModelRepo) {
        Write-Host "If you maintain a separate asset repository, you can also restore assets from: https://huggingface.co/$ModelRepo"
    }
}

if (!(Test-Path $defaultVoicePath)) {
    Write-Warning "Missing $defaultVoicePath"
    Write-Host "Place an exported default voice-state asset here, or update runtime_manifest.json to point to another voice-state path."
}

Write-Host "ONNX Runtime is ready under $runtimeRoot"
