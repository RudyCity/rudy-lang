# Boot RudyOS in QEMU (BIOS/SeaBIOS, raw disk image).
# Usage:  pwsh -File os/tools/run.ps1 [-Serial] [-Headless]
param(
    [string]$Image = "",
    [int]$Port = 8088,
    [int]$MonitorPort = 5599,
    [int]$MemoryMB = 256,
    [switch]$Headless,
    [switch]$Kill
)

$ErrorActionPreference = "Stop"
$osDir = Split-Path -Parent $PSScriptRoot
$repo = Split-Path -Parent $osDir
$qemu = Join-Path $repo "build\qemu-win64\qemu-system-x86_64.exe"
if (-not $Image) { $Image = Join-Path $osDir "build\rudyos.img" }
$log = Join-Path $osDir "build\serial.log"
$pidFile = Join-Path $osDir "build\qemu.pid"

if (-not (Test-Path $qemu)) { throw "QEMU not found at $qemu" }
if (-not (Test-Path $Image)) { throw "Image not found: $Image (run os/tools/build.sh first)" }

if (Test-Path $pidFile) {
    $old = Get-Content $pidFile -ErrorAction SilentlyContinue
    if ($old) { Stop-Process -Id $old -Force -ErrorAction SilentlyContinue }
    Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
}
Get-Process qemu-system-x86_64 -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 300

if (Test-Path $log) { Remove-Item $log -Force }

$args = @(
    "-m", "$MemoryMB",
    "-drive", "file=$Image,format=raw,if=ide,index=0",
    "-boot", "c",
    "-serial", "file:$log",
    "-monitor", "telnet:127.0.0.1:$MonitorPort,server,nowait",
    "-netdev", "user,id=n0,hostfwd=tcp:127.0.0.1:$Port-10.0.2.15:80",
    "-device", "e1000,netdev=n0",
    "-vga", "std",
    "-no-reboot"
)
if ($Headless) { $args += @("-display", "none") }

$p = Start-Process -FilePath $qemu -ArgumentList $args -PassThru -WindowStyle Hidden
$p.Id | Set-Content $pidFile
"QEMU started pid=$($p.Id) image=$Image serial=$log http=http://127.0.0.1:$Port"
