# Boot an intaken Android-x86 ISO on the *host* QEMU with the reference device
# model from docs/V0.7-PLAN.md §4, to find out what the image needs before any
# VMM exists to run it.
#
# This is host-side contract discovery, NOT RudyOS evidence: it says nothing
# about RudyOS running Android. Gate A0 in V0.7-PLAN.md is the manifest; A1+
# need the v0.6 VMM.
#
# Language note (AGENTS.md Rudy-first rule): this launcher stays PowerShell
# because it is a host bootstrap script (QEMU process lifecycle, TCP monitor
# socket, Windows job control) -- the same category as the existing
# os/tools/run.ps1, boot.ps1 and e2e.ps1. The parsing and measurement half of
# the pipeline is Rudy: os/tools/android-intake.rdy and os/tools/frameqa.rdy.
# No framing/measurement logic lives here.
#
# Usage:
#   powershell -NoProfile -File os\tools\android-preboot.ps1 [-Iso <path>]
#              [-MemoryMB 2048] [-Accel auto|whpx|tcg] [-Seconds 420]
#
# Frames land in os/build/android/preboot/tNNN.ppm and are measured with
# `rudy os/tools/frameqa.rdy <dir>`. A stale frame is never reported as a new
# one: the directory is cleared on start and each PPM is deleted before capture.
param(
    [string]$Iso = "",
    [int]$MemoryMB = 2048,
    [string]$Accel = "auto",
    [int]$Seconds = 420
)
$ErrorActionPreference = "Stop"
$osDir = Split-Path -Parent $PSScriptRoot
$repo = Split-Path -Parent $osDir
$qemu = Join-Path $repo "build\qemu-win64\qemu-system-x86_64.exe"
if (-not $Iso) { $Iso = Join-Path $osDir "build\android\android-x86_64-9.0-r2.iso" }
$outDir = Join-Path $osDir "build\android\preboot"

if (-not (Test-Path -LiteralPath $qemu)) { throw "QEMU not found: $qemu" }
if (-not (Test-Path -LiteralPath $Iso)) { throw "ISO not found: $Iso (run the intake first)" }
$null = New-Item -ItemType Directory -Force -Path $outDir

$serial = Join-Path $outDir "guest-serial.log"
$qlog = Join-Path $outDir "qemu.log"
$qerr = Join-Path $outDir "qemu-stderr.log"
Get-ChildItem -Path $outDir -Filter "t*.png" -ErrorAction SilentlyContinue | Remove-Item -Force
Get-ChildItem -Path $outDir -Filter "t*.ppm" -ErrorAction SilentlyContinue | Remove-Item -Force
Remove-Item -LiteralPath $serial, $qlog, $qerr -Force -ErrorAction SilentlyContinue

function Get-FreePort([int]$start) {
    for ($port = $start; $port -lt $start + 20; $port++) {
        try {
            $l = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $port)
            $l.Start(); $l.Stop(); return $port
        } catch { }
    }
    throw "no free TCP port near $start"
}
$monitorPort = Get-FreePort 5597

# Ask the QEMU HMP monitor for a raw PPM frame. PPM (P6/255) is what
# os/tools/frameqa.rdy reads, so the capture path needs no Python and no PNG
# encoder -- only the monitor socket QEMU already exposes.
function Get-HmpScreendump([int]$Port, [string]$Ppm) {
    try {
        $client = [System.Net.Sockets.TcpClient]::new()
        $client.Connect("127.0.0.1", $Port)
        $stream = $client.GetStream()
        $stream.ReadTimeout = 2000
        Start-Sleep -Milliseconds 200
        $buf = New-Object byte[] 4096
        try { $null = $stream.Read($buf, 0, $buf.Length) } catch { }
        $cmd = [System.Text.Encoding]::ASCII.GetBytes("screendump $Ppm`n")
        $stream.Write($cmd, 0, $cmd.Length)
        Start-Sleep -Milliseconds 400
        $client.Close()
        for ($i = 0; $i -lt 25; $i++) {
            if ((Test-Path -LiteralPath $Ppm) -and (Get-Item -LiteralPath $Ppm).Length -gt 100) {
                return $Ppm
            }
            Start-Sleep -Milliseconds 200
        }
    } catch { }
    return $null
}

Write-Host "== android preboot (host-side, not RudyOS evidence)"
Write-Host "   iso    : $Iso"
Write-Host "   model  : IDE cdrom + e1000 + std VGA + PS/2, ${MemoryMB} MiB RAM, BIOS (SeaBIOS)"
Write-Host "   monitor: 127.0.0.1:$monitorPort"

$launcher = $null
$used = $null
try {
    foreach ($candidate in $(if ($Accel -eq "auto") { @("whpx", "tcg") } else { @($Accel) })) {
        $a = @(
            "-accel", $candidate,
            "-m", "$MemoryMB",
            "-drive", "file=$Iso,media=cdrom,if=ide,index=2,readonly=on",
            "-boot", "d",
            "-vga", "std",
            "-netdev", "user,id=n0",
            "-device", "e1000,netdev=n0",
            "-display", "none",
            "-monitor", "telnet:127.0.0.1:$monitorPort,server,nowait",
            "-serial", "file:$serial",
            "-no-reboot",
            "-D", $qlog,
            "-d", "guest_errors"
        )
        $launcher = Start-Process -FilePath $qemu -ArgumentList $a -PassThru `
            -WindowStyle Hidden -RedirectStandardError $qerr
        # QEMU binds the monitor before it enters the guest; poll instead of
        # guessing with a fixed sleep.
        $up = $false
        for ($i = 0; $i -lt 40; $i++) {
            Start-Sleep -Milliseconds 250
            if ($launcher.HasExited) { break }
            $up = [bool](Get-NetTCPConnection -State Listen -LocalPort $monitorPort -ErrorAction SilentlyContinue)
            if ($up) { break }
        }
        if ($up -and -not $launcher.HasExited) { $used = $candidate; break }
        $why = ""
        if (Test-Path -LiteralPath $qerr) { $why = (Get-Content -LiteralPath $qerr -ErrorAction SilentlyContinue | Select-Object -Last 3) -join " | " }
        Write-Host "   accel $candidate did not come up ($why)"
        if ($launcher -and -not $launcher.HasExited) {
            try { $null = & taskkill.exe /PID $launcher.Id /T /F 2>&1 } catch { }
        }
        $launcher = $null
    }
    if (-not $launcher) { throw "QEMU did not start with any accelerator (see $qerr)" }
    Write-Host "   accel  : $used (pid $($launcher.Id))"

    $marks = @(15, 45, 80, 120, 180, 240, 300, 360) | Where-Object { $_ -lt $Seconds }
    $marks = @($marks + $Seconds) | Sort-Object -Unique
    $start = Get-Date
    foreach ($mark in $marks) {
        $delay = $mark - ((Get-Date) - $start).TotalSeconds
        if ($delay -gt 0) { Start-Sleep -Seconds ([int][math]::Ceiling($delay)) }
        $ppm = Join-Path $outDir ("t{0:d3}.ppm" -f $mark)
        Remove-Item -LiteralPath $ppm -Force -ErrorAction SilentlyContinue
        $ppm = Get-HmpScreendump -Port $monitorPort -Ppm $ppm
        $size = if ($ppm -and (Test-Path -LiteralPath $ppm)) { (Get-Item -LiteralPath $ppm).Length } else { 0 }
        Write-Host ("   t={0,3}s  framebuffer {1}" -f $mark, $(if ($size) { "$size bytes -> $ppm" } else { "FAILED" }))
        if ($launcher.HasExited) {
            Write-Host "   guest exited early (code $($launcher.ExitCode))"
            break
        }
    }
} finally {
    if ($launcher -and -not $launcher.HasExited) {
        try { $null = & taskkill.exe /PID $launcher.Id /T /F 2>&1 } catch { }
        Start-Sleep -Milliseconds 300
    }
    # Only ever kill the process this run started; never another agent's VM.
    if ($launcher) {
        Get-Process -Id $launcher.Id -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    }
}

$serialBytes = if (Test-Path -LiteralPath $serial) { (Get-Item -LiteralPath $serial).Length } else { 0 }
Write-Host ""
Write-Host "== result"
Write-Host ("   accel used     : {0}" -f $used)
Write-Host ("   guest serial   : {0} bytes ({1})" -f $serialBytes, $serial)
Write-Host ("   screenshots    : {0}" -f $outDir)
Write-Host ("   frame stats    : rudy os/tools/frameqa.rdy {0}" -f $outDir)
if ($serialBytes -gt 0) {
    Write-Host "   --- guest serial tail ---"
    Get-Content -LiteralPath $serial -Tail 15 | ForEach-Object { Write-Host ("   " + $_) }
} else {
    Write-Host "   guest wrote nothing to COM1 (Android's cmdline has no console=ttyS0);"
    Write-Host "   the frames are the evidence for this probe."
}
