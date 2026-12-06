# Rebuild the RudyOS image safely (kills a running QEMU first: it locks the image).
$ErrorActionPreference = "Stop"
$osDir = Split-Path -Parent $PSScriptRoot
$repo = Split-Path -Parent $osDir
$image = Join-Path $osDir "build\rudyos.img"
$kernel = Join-Path $osDir "build\kernel.bin"

Get-Process qemu-system-x86_64 -ErrorAction SilentlyContinue | ForEach-Object { $_.Kill() }
Start-Sleep -Seconds 2
Remove-Item (Join-Path $osDir "build\serial.log") -Force -ErrorAction SilentlyContinue

$drive = $osDir.Substring(0,1).ToLower(); $wslOs = "/mnt/$drive" + ($osDir.Substring(2) -replace '\\', '/'); & wsl -d Ubuntu bash "$wslOs/tools/build.sh"
if ($LASTEXITCODE -ne 0) { throw "WSL build failed" }
Start-Sleep -Milliseconds 300

$k = (Get-Item $kernel).LastWriteTime
$i = (Get-Item $image).LastWriteTime
if ($i -lt $k) { throw "image is stale: image=$i kernel=$k" }
"image rebuilt: $image ($($i))"

