<#
.SYNOPSIS
    Re-streams a local video file as a looping RTSP feed using MediaMTX + ffmpeg.
.DESCRIPTION
    Windows Setup (one-time):
      1. Download MediaMTX for Windows (amd64) from:
         https://github.com/bluenviron/mediamtx/releases
      2. Extract mediamtx.exe into tools\mediamtx\mediamtx.exe (or add it to PATH).
      3. Run this script:
         powershell -ExecutionPolicy Bypass -File scripts\stream_rtsp.ps1 -VideoPath data\samples\test_traffic.mp4
      4. Point config.yaml uri to: rtsp://127.0.0.1:8554/traffic (with mode: "live")
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$VideoPath,
    [string]$StreamName = "traffic",
    [int]$Port = 8554
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $VideoPath)) {
    Write-Error "Video file not found: $VideoPath"
}

$mediamtx = Get-Command mediamtx -ErrorAction SilentlyContinue
$localMtx = Join-Path $PSScriptRoot "..\tools\mediamtx\mediamtx.exe"
if ($mediamtx) {
    $mtxExe = $mediamtx.Source
} elseif (Test-Path $localMtx) {
    $mtxExe = (Resolve-Path $localMtx).Path
} else {
    Write-Host "MediaMTX not found!" -ForegroundColor Red
    Write-Host "Download mediamtx_windows_amd64.zip from https://github.com/bluenviron/mediamtx/releases"
    Write-Host "and extract mediamtx.exe to: tools\mediamtx\mediamtx.exe"
    exit 1
}

$mtxProc = Start-Process -FilePath $mtxExe -WorkingDirectory (Split-Path $mtxExe) -PassThru -WindowStyle Minimized
Start-Sleep -Seconds 1

$rtspUrl = "rtsp://127.0.0.1:$Port/$StreamName"
Write-Host "Streaming $VideoPath in a loop to $rtspUrl" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop." -ForegroundColor Yellow

try {
    ffmpeg -re -stream_loop -1 -i $VideoPath -c:v libx264 -preset veryfast -tune zerolatency -an -f rtsp $rtspUrl
} finally {
    if ($mtxProc -and -not $mtxProc.HasExited) {
        Stop-Process -Id $mtxProc.Id -Force
    }
}
