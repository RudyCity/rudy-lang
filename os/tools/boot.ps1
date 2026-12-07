# Boot the built RudyOS image in QEMU. Run this as a background job:
#   & os/tools/boot.ps1 [-Port 8090] [-Pcap] [-NoNet]
param(
    [int]$Port = 8090,
    [int]$MonitorPort = 5599,
    [int]$MemoryMB = 256,
    [string]$Cpu = "",
    [switch]$Pcap,
    [switch]$NoNet
)
$ErrorActionPreference = "Stop"
$osDir = Split-Path -Parent $PSScriptRoot
$repo = Split-Path -Parent $osDir
$qemu = Join-Path $repo "build\qemu-win64\qemu-system-x86_64.exe"
$image = Join-Path $osDir "build\rudyos.img"
$serial = Join-Path $osDir "build\serial.log"

if (-not (Test-Path $qemu)) { throw "QEMU missing at $qemu" }
if (-not (Test-Path $image)) { throw "image missing; run tools/rebuild.ps1" }

$qemuArgs = @(
    "-L", (Join-Path $repo "build\qemu-win64\share"),
    "-m", "$MemoryMB",
    "-drive", "file=$image,format=raw,if=ide,index=0",
    "-boot", "c",
    "-serial", "file:$serial",
    "-monitor", "telnet:127.0.0.1:$MonitorPort,server,nowait",
    "-vga", "std",
    "-display", "none"
)
if ($Cpu -ne "") {
    $qemuArgs += @("-cpu", $Cpu)
}
if (-not $NoNet) {
    $qemuArgs += @("-netdev", "user,id=n0,hostfwd=tcp:127.0.0.1:$Port-10.0.2.15:80")
    $qemuArgs += @("-device", "e1000,netdev=n0")
    if ($Pcap) {
        $pcapFile = Join-Path $osDir "build\net.pcap"
        $qemuArgs += @("-object", "filter-dump,id=f0,netdev=n0,file=$pcapFile")
    }
}

& $qemu @qemuArgs

