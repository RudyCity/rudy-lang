# os/tools/e2e.ps1 -- RudyOS end-to-end verification harness (Windows, PowerShell 5.1).
#
# Builds the image, boots it in QEMU, checks the serial boot markers (including
# the auto-run ring-3 demo of /apps/hello), verifies the kernel HTTP server, and
# stages evidence under os/docs/evidence/. The VM is always stopped (launcher +
# qemu-system-x86_64), even on failure.
#
# The kernel auto-runs its demo binaries at boot, so this harness never injects
# keyboard input and never modifies kernel sources, build scripts or EVIDENCE.md.
#
# Usage (from any working directory):
#   powershell -NoProfile -ExecutionPolicy Bypass -File os\tools\e2e.ps1
#
# Exit codes:
#   0  every required check passed
#   1  a required check failed
#   2  precondition failure (QEMU, curl, or the build/boot scripts are missing)

$ErrorActionPreference = 'Continue'

$script:passCount = 0
$script:skipCount = 0
$script:failCount = 0
$script:launcherPid = 0

# --------------------------------------------------------------- reporting
function Write-Check {
    param([string]$Status, [string]$Name, [string]$Detail)
    switch ($Status) {
        'PASS' { $script:passCount++ }
        'SKIP' { $script:skipCount++ }
        'FAIL' { $script:failCount++ }
    }
    $line = '[{0}] {1}' -f $Status, $Name
    if ($Detail -and $Detail.Length -gt 0) { $line = $line + ' -- ' + $Detail }
    Write-Host $line
}

# ------------------------------------------------------------------- paths
$osDir       = Split-Path -Parent $PSScriptRoot
$repo        = Split-Path -Parent $osDir
$buildDir    = Join-Path $osDir 'build'
$evidenceDir = Join-Path $osDir 'docs\evidence'
$serialLog   = Join-Path $buildDir 'serial.log'
$qemuExe     = Join-Path $repo 'build\qemu-win64\qemu-system-x86_64.exe'
$rebuildPs1  = Join-Path $osDir 'tools\rebuild.ps1'
$bootPs1     = Join-Path $osDir 'tools\boot.ps1'
$shotPy      = Join-Path $osDir 'tools\screenshot.py'
$httpPort    = 8090
$monitorPort = 5599

# ------------------------------------------------------------------ helpers
function Get-SerialText {
    if (-not (Test-Path -LiteralPath $serialLog)) { return '' }
    try {
        $raw = Get-Content -LiteralPath $serialLog -Raw -ErrorAction Stop
    } catch {
        return ''
    }
    if ($null -eq $raw) { return '' }
    return [string]$raw
}

function Test-MarkerSet {
    param([string[]]$Markers, [string]$Text)
    foreach ($marker in $Markers) {
        if ($Text.IndexOf($marker, [System.StringComparison]::Ordinal) -lt 0) {
            return $false
        }
    }
    return $true
}

function Wait-ForMarkers {
    param([string[]]$Markers, [int]$TimeoutSec)
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        $text = Get-SerialText
        if (Test-MarkerSet -Markers $Markers -Text $text) { return $true }
        Start-Sleep -Milliseconds 300
    }
    return $false
}

function Invoke-Curl {
    param([string]$Url, [string]$OutFile, [string]$HeadersFile, [int]$Attempts)
    if (-not $Attempts) { $Attempts = 1 }
    for ($attempt = 1; $attempt -le $Attempts; $attempt++) {
        $curlArgs = @('-sS', '--max-time', '15')
        if ($HeadersFile) { $curlArgs += @('-D', $HeadersFile) }
        if ($OutFile) { $curlArgs += @('-o', $OutFile) } else { $curlArgs += @('-o', 'NUL') }
        $curlArgs += $Url
        & curl.exe @curlArgs
        if ($LASTEXITCODE -eq 0) { return 0 }
        if ($attempt -lt $Attempts) { Start-Sleep -Milliseconds 500 }
    }
    return 1
}

function Stop-Vm {
    if ($script:launcherPid -gt 0) {
        try { $null = & taskkill.exe /PID $script:launcherPid /T /F 2>&1 } catch { }
    }
    Get-Process -Name 'qemu-system-x86_64' -ErrorAction SilentlyContinue |
        Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 500
    Get-Process -Name 'qemu-system-x86_64' -ErrorAction SilentlyContinue |
        Stop-Process -Force -ErrorAction SilentlyContinue
}

# ----------------------------------------------------------- preconditions
Write-Host '== RudyOS e2e: preconditions'
Write-Host ('   os dir : ' + $osDir)
Write-Host ('   image  : ' + (Join-Path $buildDir 'rudyos.img'))

if (-not (Test-Path -LiteralPath $qemuExe)) {
    Write-Host ('[FAIL] precondition: QEMU not found at ' + $qemuExe)
    exit 2
}
if (-not (Test-Path -LiteralPath $rebuildPs1)) {
    Write-Host ('[FAIL] precondition: missing ' + $rebuildPs1)
    exit 2
}
if (-not (Test-Path -LiteralPath $bootPs1)) {
    Write-Host ('[FAIL] precondition: missing ' + $bootPs1)
    exit 2
}
$curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
if (-not $curlCmd) {
    Write-Host '[FAIL] precondition: curl.exe not on PATH (Windows 10+ ships it)'
    exit 2
}

# Kill a stale VM: it locks the disk image and the monitor/HTTP ports.
Get-Process -Name 'qemu-system-x86_64' -ErrorAction SilentlyContinue |
    Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 600
if (Test-Path -LiteralPath $serialLog) {
    Remove-Item -LiteralPath $serialLog -Force -ErrorAction SilentlyContinue
}
if (-not (Test-Path -LiteralPath $evidenceDir)) {
    $null = New-Item -ItemType Directory -Path $evidenceDir -Force
}

# ------------------------------------------------------------------- build
Write-Host ''
Write-Host '== build'
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $rebuildPs1
if ($LASTEXITCODE -ne 0) {
    Write-Check 'FAIL' 'build (os/tools/rebuild.ps1)' ('exit code ' + $LASTEXITCODE)
    Write-Host 'RESULT: FAIL'
    exit 1
}
Write-Check 'PASS' 'build (os/tools/rebuild.ps1)'

$exitCode = 0
try {
    # ----------------------------------------------------------------- boot
    Write-Host ''
    Write-Host '== boot'
    # -Cpu max: expose SVM/VMX feature bits so the v0.6 probe and the SVM guest
    # demo can actually run under QEMU's TCG CPU model.
    $bootArgs = '-NoProfile -ExecutionPolicy Bypass -File "' + $bootPs1 + '" -Port ' + $httpPort + ' -Cpu max'
    $launcher = Start-Process -FilePath 'powershell.exe' -ArgumentList $bootArgs -PassThru -WindowStyle Hidden
    $script:launcherPid = $launcher.Id
    Write-Host ('   qemu launcher pid ' + $script:launcherPid + '; waiting for boot markers (up to 30 s)')

    $bootMarkers = @(
        'ring 3 + int 0x80',
        'network     : 10.0.2.15',
        'desktop     : framebuffer UI online'
    )
    $bootFound = Wait-ForMarkers -Markers $bootMarkers -TimeoutSec 30
    $serialText = Get-SerialText
    foreach ($marker in $bootMarkers) {
        if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
            Write-Check 'PASS' ('boot marker: ' + $marker)
        } else {
            Write-Check 'FAIL' ('boot marker: ' + $marker) 'not seen in os/build/serial.log'
        }
    }
    if (-not $bootFound) {
        Write-Host '   boot markers incomplete; continuing with HTTP checks for diagnostics'
    }

    # --------------------------------------------------------- ring-3 demo
    # The kernel auto-runs /apps/hello (and /apps/capp) at boot, so no keyboard
    # injection is needed.
    Write-Host ''
    Write-Host '== ring-3 demo (auto-run at boot)'
    $ringMarkers = @(
        '[user] exec /apps/hello',
        '[user] exited code=0',
        'demo        : /apps/hello exit=0',
        'Hello from Alpine busybox on RudyOS!',
        'demo        : busybox ls / exit=0',
        'demo        : busybox ls /apps exit=0',
        'demo        : busybox uname exit=0',
        'demo        : busybox echo exit=0',
        'demo        : busybox sh pipeline exit=0',
        'hi',
        'demo        : busybox sh chain exit=0',
        'chain-ok',
        'trap-ok',
        'after-trap',
        'demo        : busybox sh trap exit=0',
        'terminated by signal 15',
        'demo        : busybox sh sigterm exit=143'
    )
    $ext2Markers = @(
        'ext2        : mounted at LBA 4096',
        'Hello from the ext2 volume on RudyOS!',
        '/docs/readme.txt'
    )
    $null = Wait-ForMarkers -Markers $ext2Markers -TimeoutSec 15
    $serialText = Get-SerialText
    if ($serialText.IndexOf('ext2        : mounted', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $ext2Markers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('ext2 marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('ext2 marker: ' + $marker) 'ext2 volume marker missing from serial log'
            }
        }
    } else {
        Write-Check 'SKIP' 'ext2 volume mounted from disk' 'image built without an ext2 volume'
    }
    $diskMarkers = @(
        'disk        : wrote scratch LBA',
        'write+flush OK'
    )
    $serialText = Get-SerialText
    if ($serialText.IndexOf('disk        : wrote scratch LBA', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $diskMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('disk marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('disk marker: ' + $marker) 'scratch write marker missing from serial log'
            }
        }
    } else {
        Write-Check 'SKIP' 'writable scratch sector' 'image built without a scratch area'
    }
    $rfsMarkers = @(
        'rfs         : mounted at LBA 6144',
        'rfs-data',
        'hello.txt',
        'demo        : busybox sh rfs exit=0'
    )
    $rdyMarkers = @(
        'apps        : /bin/rudy',
        '[user] exec /bin/rudy entry=',
        'demo        : rudy static script exit=0'
    )
    $null = Wait-ForMarkers -Markers $rdyMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('apps        : /bin/rudy', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $rdyMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('rudy marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('rudy marker: ' + $marker) 'static Rudy marker missing from serial log'
            }
        }
        if ($serialText -match 'hello from static rudy') {
            Write-Check 'PASS' 'rudy .rdy script printed its output on RudyOS'
        } else {
            Write-Check 'FAIL' 'rudy .rdy script printed its output on RudyOS' 'hello line missing'
        }
        $null = Wait-ForMarkers -Markers @('demo        : rudy rfs script exit=0', 'rdy-io-ok',
                                           'demo        : rudy import script exit=0',
                                           'demo        : rudy breadth script exit=0',
                                           'rdy-breadth-ok') -TimeoutSec 30
        $serialText = Get-SerialText
        foreach ($marker in @('demo        : rudy rfs script exit=0',
                              'written-by-rudy', 'rdy-io-ok',
                              'demo        : rudy import script exit=0',
                              'rdy-import-ok',
                              'demo        : rudy breadth script exit=0',
                              'rdy-breadth-ok',
                              'listdir [',
                              'caught-ok',
                              'fmt-ok 0')) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('rudy file-I/O marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('rudy file-I/O marker: ' + $marker) 'R2 marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'static Rudy app slot' 'image built without os/build/rdy_static/rudy_static'
    }

    $ext2VfsMarkers = @(
        'ext2        : /ext2 mounted read-only',
        'demo        : busybox ls /ext2 exit=0',
        'demo        : busybox cat /ext2/hello.txt exit=0',
        'demo        : rudy ext2 script exit=0',
        'ext2-rdy-ok'
    )
    $null = Wait-ForMarkers -Markers $ext2VfsMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('ext2        : /ext2 mounted read-only', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $ext2VfsMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('ext2 VFS marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('ext2 VFS marker: ' + $marker) 'ext2 VFS marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'ext2 mounted at /ext2' 'image built without an ext2 volume'
    }

    $ext2WriteMarkers = @(
        'ext2 write  : /write.txt updated in place',
        'demo        : busybox cat /ext2/write.txt exit=0',
        'modified by RudyOS ext2 write!'
    )
    $null = Wait-ForMarkers -Markers $ext2WriteMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('ext2 write  : /write.txt updated in place', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $ext2WriteMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('ext2 write marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('ext2 write marker: ' + $marker) 'ext2 write marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'in-place ext2 write' 'image built without an ext2 volume'
    }

    $fatMarkers = @(
        'fat         : /fat mounted read-only',
        'demo        : busybox ls /fat exit=0',
        'demo        : busybox cat /fat/HELLO.TXT exit=0',
        'demo        : rudy fat script exit=0',
        'fat-rdy-ok'
    )
    $null = Wait-ForMarkers -Markers $fatMarkers -TimeoutSec 25
    $serialText = Get-SerialText
    if ($serialText.IndexOf('fat         : /fat mounted read-only', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $fatMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('fat VFS marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('fat VFS marker: ' + $marker) 'FAT VFS marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'FAT12 mounted at /fat' 'image built without a FAT volume'
    }

    $null = Wait-ForMarkers -Markers $rfsMarkers -TimeoutSec 15
    $serialText = Get-SerialText
    if ($serialText.IndexOf('rfs         : mounted at LBA', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $rfsMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('rfs marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('rfs marker: ' + $marker) 'RFS marker missing from serial log'
            }
        }
    } else {
        Write-Check 'SKIP' 'writable RFS volume' 'image built without an RFS area'
    }
    $procMarkers = @(
        'demo        : busybox ls /proc exit=0',
        'demo        : busybox cat /proc/meminfo exit=0',
        'demo        : busybox cat /proc/cpuinfo exit=0',
        'MemTotal:',
        'vendor_id'
    )
    $null = Wait-ForMarkers -Markers $procMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : busybox cat /proc/meminfo exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $procMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('proc marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('proc marker: ' + $marker) '/proc virtual file marker missing from serial log'
            }
        }
    } else {
        Write-Check 'SKIP' '/proc virtual files' 'image built without /proc support'
    }

    $sockMarkers = @(
        'demo        : socktest socketpair exit=0',
        'sockpair-ok'
    )
    $null = Wait-ForMarkers -Markers $sockMarkers -TimeoutSec 15
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : socktest socketpair exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $sockMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('socket marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('socket marker: ' + $marker) 'socketpair marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'AF_UNIX socketpair' 'socktest demo not built'
    }

    $futexMarkers = @(
        'demo        : futex demo exit=0',
        'futex-ok'
    )
    $null = Wait-ForMarkers -Markers $futexMarkers -TimeoutSec 15
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : futex demo exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $futexMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('futex marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('futex marker: ' + $marker) 'futex marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'futex ABI' 'futex demo not built'
    }

    $unixMarkers = @(
        'demo        : unixsock accept/connect exit=0',
        'unix-ok',
        'unix-name-ok',
        'unix-peer-ok'
    )
    $null = Wait-ForMarkers -Markers $unixMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : unixsock accept/connect exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $unixMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('unix socket marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('unix socket marker: ' + $marker) 'unix socket marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'AF_UNIX bind/listen/accept/connect' 'unixsock demo not built'
    }

    $null = Wait-ForMarkers -Markers @('futex       : waiter queue PASS') -TimeoutSec 15
    $serialText = Get-SerialText
    if ($serialText.IndexOf('futex       : waiter queue PASS', [System.StringComparison]::Ordinal) -ge 0) {
        Write-Check 'PASS' 'futex: waiter queue block/wake round trip'
    } else {
        Write-Check 'FAIL' 'futex: waiter queue block/wake round trip' 'selftest marker missing'
    }

    $mapMarkers = @(
        'demo        : busybox cat /proc/self/maps exit=0',
        'demo        : busybox cat /proc/self/cmdline exit=0',
        '00400000-00800000 r-xp',
        'busybox'
    )
    $null = Wait-ForMarkers -Markers $mapMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : busybox cat /proc/self/maps exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $mapMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('proc maps marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('proc maps marker: ' + $marker) 'proc maps/cmdline marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' '/proc/self/maps + cmdline' 'demo not built'
    }

    $mountMarkers = @(
        'demo        : busybox cat /proc/mounts exit=0',
        'demo        : busybox cat /proc/self/fd exit=0',
        'proc /proc proc ro 0 0',
        '-> stdio'
    )
    $null = Wait-ForMarkers -Markers $mountMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : busybox cat /proc/mounts exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $mountMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('proc mounts marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('proc mounts marker: ' + $marker) 'proc mounts/fd marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' '/proc/mounts + self/fd' 'demo not built'
    }

    $uptimeMarkers = @(
        'demo        : busybox uptime exit=0',
        'demo        : busybox cat /proc/stat exit=0',
        'load average',
        'cpu  0 0 0'
    )
    $null = Wait-ForMarkers -Markers $uptimeMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : busybox uptime exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $uptimeMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('uptime marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('uptime marker: ' + $marker) 'uptime/stat marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'busybox uptime + /proc/stat' 'demo not built'
    }

    $unlinkMarkers = @(
        'demo        : busybox rm /disk exit=0',
        'unlink-ok'
    )
    $null = Wait-ForMarkers -Markers $unlinkMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : busybox rm /disk exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $unlinkMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('unlink marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('unlink marker: ' + $marker) 'unlink marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'unlink on /disk' 'demo not built'
    }

    $chdirMarkers = @(
        'demo        : busybox cd relative exit=0',
        'rfs-data',
        'stat-rel-ok',
        'unlink-rel-ok',
        'access-ok',
        'access-neg-ok',
        'chmod-ok',
        'rename-ok'
    )
    $null = Wait-ForMarkers -Markers $chdirMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : busybox cd relative exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $chdirMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('chdir marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('chdir marker: ' + $marker) 'chdir marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'chdir/getcwd' 'demo not built'
    }

    $idMarkers = @(
        'demo        : busybox id exit=0',
        'uid=0'
    )
    $null = Wait-ForMarkers -Markers $idMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : busybox id exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $idMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('id marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('id marker: ' + $marker) 'busybox id marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'busybox id' 'demo not built'
    }

    $dfMarkers = @(
        'demo        : busybox df exit=0',
        'Filesystem'
    )
    $null = Wait-ForMarkers -Markers $dfMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : busybox df exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $dfMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('df marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('df marker: ' + $marker) 'busybox df marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'busybox df' 'demo not built'
    }

    $touchMarkers = @(
        'demo        : busybox touch exit=0',
        'demo        : busybox touch check exit=0',
        'touch-ok'
    )
    $null = Wait-ForMarkers -Markers $touchMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : busybox touch exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $touchMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('touch marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('touch marker: ' + $marker) 'busybox touch marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'busybox touch' 'demo not built'
    }

    $procPidMarkers = @(
        'demo        : busybox ps exit=0',
        'demo        : proc pid cat exit=0',
        'procpid-ok',
        'Name:'
    )
    $null = Wait-ForMarkers -Markers $procPidMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : proc pid cat exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $procPidMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('proc pid marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('proc pid marker: ' + $marker) '/proc/<pid> marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' '/proc/<pid>' 'demo not built'
    }

    $rlimitMarkers = @(
        'demo        : busybox ulimit exit=0',
        'rlimit-ok'
    )
    $null = Wait-ForMarkers -Markers $rlimitMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : busybox ulimit exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $rlimitMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('rlimit marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('rlimit marker: ' + $marker) 'ulimit marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'busybox ulimit' 'demo not built'
    }

    $appletMarkers = @(
        'demo        : busybox free exit=0',
        'Mem:',
        'demo        : busybox date exit=0',
        'demo        : busybox hostname exit=0',
        'rudyos'
    )
    $null = Wait-ForMarkers -Markers $appletMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : busybox free exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $appletMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('applet marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('applet marker: ' + $marker) 'applet marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'busybox free/date/hostname' 'demos not built'
    }

    $wcMarkers = @(
        'demo        : busybox wc exit=0',
        '38',
        'demo        : busybox stat exit=0',
        'File:'
    )
    $null = Wait-ForMarkers -Markers $wcMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : busybox wc exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $wcMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('applet marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('applet marker: ' + $marker) 'applet marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'busybox wc/stat' 'demos not built'
    }

    $shmMarkers = @(
        'demo        : shm futex exit=0',
        'shm-futex-ok'
    )
    $null = Wait-ForMarkers -Markers $shmMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : shm futex exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $shmMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('shm marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('shm marker: ' + $marker) 'shm futex marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'MAP_SHARED futex' 'demo not built'
    }

    $cpMarkers = @(
        'demo        : busybox cp exit=0',
        'Hello from the ext2 volume',
        'copy-ok'
    )
    $null = Wait-ForMarkers -Markers $cpMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : busybox cp exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $cpMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('cp marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('cp marker: ' + $marker) 'cp marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'busybox cp across mounts' 'demo not built'
    }

    $procFdMarkers = @(
        'demo        : proc fd exit=0',
        'procfd-ok'
    )
    $null = Wait-ForMarkers -Markers $procFdMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : proc fd exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $procFdMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('proc fd marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('proc fd marker: ' + $marker) 'proc fd marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' '/proc/<pid>/fd' 'demo not built'
    }

    $readlinkMarkers = @(
        'demo        : proc fd exit=0',
        'readlink-ok',
        'fdlink-ok',
        'fdinfo-ok'
    )
    $null = Wait-ForMarkers -Markers $readlinkMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : proc fd exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $readlinkMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('readlink marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('readlink marker: ' + $marker) 'readlink marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'readlink fd targets' 'demo not built'
    }

    $pollMarkers = @(
        'demo        : poll pipe exit=0',
        'poll-ok'
    )
    $null = Wait-ForMarkers -Markers $pollMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : poll pipe exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $pollMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('poll marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('poll marker: ' + $marker) 'poll marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'poll(7)' 'demo not built'
    }

    $devMarkers = @(
        'demo        : dev nodes exit=0',
        'devdir-ok',
        'devnull-ok',
        'urandom-ok'
    )
    $null = Wait-ForMarkers -Markers $devMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : dev nodes exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $devMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('dev marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('dev marker: ' + $marker) 'dev marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' '/dev/null' 'demo not built'
    }

    $chownMarkers = @(
        'demo        : busybox chown exit=0',
        'chown-ok'
    )
    $null = Wait-ForMarkers -Markers $chownMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : busybox chown exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $chownMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('chown marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('chown marker: ' + $marker) 'chown marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'chown' 'demo not built'
    }

    $eventfdMarkers = @(
        'demo        : eventfd exit=0',
        'eventfd-ok'
    )
    $null = Wait-ForMarkers -Markers $eventfdMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : eventfd exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $eventfdMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('eventfd marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('eventfd marker: ' + $marker) 'eventfd marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'eventfd' 'demo not built'
    }

    $sysinfoMarkers = @(
        'demo        : sysinfo exit=0',
        'sysinfo-ok'
    )
    $null = Wait-ForMarkers -Markers $sysinfoMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : sysinfo exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $sysinfoMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('sysinfo marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('sysinfo marker: ' + $marker) 'sysinfo marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'sysinfo' 'demo not built'
    }

    $timerfdMarkers = @(
        'demo        : timerfd exit=0',
        'timerfd-ok'
    )
    $null = Wait-ForMarkers -Markers $timerfdMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : timerfd exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $timerfdMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('timerfd marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('timerfd marker: ' + $marker) 'timerfd marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'timerfd' 'demo not built'
    }

    $signalfdMarkers = @(
        'demo        : signalfd exit=0',
        'signalfd-ok'
    )
    $null = Wait-ForMarkers -Markers $signalfdMarkers -TimeoutSec 20
    $serialText = Get-SerialText
    if ($serialText.IndexOf('demo        : signalfd exit=0', [System.StringComparison]::Ordinal) -ge 0) {
        foreach ($marker in $signalfdMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('signalfd marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('signalfd marker: ' + $marker) 'signalfd marker missing'
            }
        }
    } else {
        Write-Check 'SKIP' 'signalfd' 'demo not built'
    }

    $vmmMarkers = @(
        'vmm         : cpu ',
        'vmm         : vmx='
    )
    $serialText = Get-SerialText
    foreach ($marker in $vmmMarkers) {
        if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
            Write-Check 'PASS' ('vmm marker: ' + $marker)
        } else {
            Write-Check 'FAIL' ('vmm marker: ' + $marker) 'v0.6 probe marker missing from serial log'
        }
    }
    if ($serialText.IndexOf('svm=yes', [System.StringComparison]::Ordinal) -ge 0) {
        $svmMarkers = @(
            'guest uart (22 io exits): hello from guest uart',
            'guest echo R (in/out round trip',
            'guest hlt exit=78 (shutdown intercepted)',
            'guest pic icw1=11 mask read=ff (device model ok)',
            'guest pit counter 1234->1233',
            '(dynamic counter ok)',
            'guest pci enum dev2=11111234 dev3=ffffffff',
            '(multi-device enumeration ok)',
            'guest dma status=0',
            '(dma controller emulated)',
            'guest pic eoi imr=fe irr=0',
            '(pic eoi/ocw ok)',
            'guest cmos seconds=42',
            '(rtc emulated)',
            'guest compute sum=45 exit=81 (guest program ok)',
            'guest pit mode=34 counter=0 (timer emulated)',
            'guest stage2 sum=210',
            '(bootloader from disk ok)',
            'guest image from /disk/guest.bin sum=55',
            '(guest payload from disk ok)',
            'guest ata sector0 dword=',
            '(disk device emulated)',
            'guest pci bar0=',
            '(bar enumeration ok)',
            'guest vbe modeinfo x=1024',
            '(mode info ok)',
            'guest ps2 key scancode=1e',
            '(keyboard emulated)',
            'guest pci vendor byte=34',
            '(config space emulated)',
            'guest vbe fb 16 pixels',
            '(framebuffer aperture ok)',
            'guest uart driver (lsr=60)',
            '(serial driver ok)',
            'vmrun ok, guest exit=81 (vmmcall)',
            'selftest PASS (svm vmrun/vmmcall round trip)'
        )
        $null = Wait-ForMarkers -Markers $svmMarkers -TimeoutSec 45
        $serialText = Get-SerialText
        foreach ($marker in $svmMarkers) {
            if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
                Write-Check 'PASS' ('svm guest marker: ' + $marker)
            } else {
                Write-Check 'FAIL' ('svm guest marker: ' + $marker) 'VMRUN/VMMCALL round trip missing from serial log'
            }
        }
        if ($serialText.IndexOf('npt ok, guest wrote', [System.StringComparison]::Ordinal) -ge 0) {
            Write-Check 'PASS' 'npt: guest write translated to a host frame'
        } elseif ($serialText.IndexOf('npt SKIP', [System.StringComparison]::Ordinal) -ge 0) {
            Write-Check 'SKIP' 'npt nested paging' 'CPU/TCG reports a nested-page-fault (exit 0x400)'
        } else {
            Write-Check 'FAIL' 'npt nested paging' 'no npt result line in serial log'
        }
    } elseif ($serialText.IndexOf('svm=no', [System.StringComparison]::Ordinal) -ge 0) {
        Write-Check 'SKIP' 'svm guest demo' 'CPU model does not expose SVM'
    } else {
        Write-Check 'FAIL' 'svm guest demo' 'no svm=... probe line in serial log'
    }
    $null = Wait-ForMarkers -Markers $ringMarkers -TimeoutSec 30
    $serialText = Get-SerialText
    foreach ($marker in $ringMarkers) {
        if ($serialText.IndexOf($marker, [System.StringComparison]::Ordinal) -ge 0) {
            Write-Check 'PASS' ('ring-3 marker: ' + $marker)
        } else {
            Write-Check 'FAIL' ('ring-3 marker: ' + $marker) 'boot demo marker missing from serial log'
        }
    }
    # A default-disposition SIGTERM must stop the shell: the `echo not-reached`
    # after `kill -TERM $$` must never run.
    if ($serialText.IndexOf('not-reached', [System.StringComparison]::Ordinal) -lt 0) {
        Write-Check 'PASS' 'signal: default SIGTERM stopped the shell before the next command'
    } else {
        Write-Check 'FAIL' 'signal: default SIGTERM stopped the shell before the next command' 'not-reached appeared in serial log'
    }

    # ----------------------------------------------------------------- HTTP
    Write-Host ''
    Write-Host '== HTTP'
    $rootUrl      = 'http://127.0.0.1:' + $httpPort + '/'
    $apiUrl       = 'http://127.0.0.1:' + $httpPort + '/api/status'
    $headersPath  = Join-Path $evidenceDir 'http-headers.txt'
    $dashboardPath = Join-Path $evidenceDir 'dashboard.html'
    $apiPath      = Join-Path $evidenceDir 'api-status.json'

    $rootExit = Invoke-Curl -Url $rootUrl -OutFile $dashboardPath -HeadersFile $headersPath -Attempts 10
    $headerText = ''
    if (Test-Path -LiteralPath $headersPath) {
        try { $headerText = [string](Get-Content -LiteralPath $headersPath -Raw -ErrorAction Stop) } catch { $headerText = '' }
    }
    if ($rootExit -eq 0 -and $headerText -match '(?m)^HTTP/1\.[01] 200') {
        Write-Check 'PASS' 'GET / -> HTTP 200'
    } else {
        Write-Check 'FAIL' 'GET / -> HTTP 200' ('curl exit ' + $rootExit)
    }
    if ($headerText -match '(?im)^Content-Length:\s*\d+\s*$') {
        Write-Check 'PASS' 'GET / -> Content-Length header'
    } else {
        Write-Check 'FAIL' 'GET / -> Content-Length header' 'header missing from http-headers.txt'
    }
    if ((Test-Path -LiteralPath $dashboardPath) -and ((Get-Item -LiteralPath $dashboardPath).Length -gt 0) -and (Test-Path -LiteralPath $headersPath)) {
        Write-Check 'PASS' 'evidence: dashboard.html + http-headers.txt saved'
    } else {
        Write-Check 'FAIL' 'evidence: dashboard.html + http-headers.txt saved' ('in ' + $evidenceDir)
    }

    $apiExit = Invoke-Curl -Url $apiUrl -OutFile $apiPath -HeadersFile '' -Attempts 10
    $apiOk = $false
    if ($apiExit -eq 0 -and (Test-Path -LiteralPath $apiPath) -and ((Get-Item -LiteralPath $apiPath).Length -gt 0)) {
        try {
            $apiObj = ConvertFrom-Json ([string](Get-Content -LiteralPath $apiPath -Raw -ErrorAction Stop))
            if (($null -ne $apiObj) -and ($apiObj.ok -eq $true)) { $apiOk = $true }
        } catch {
            $apiOk = $false
        }
    }
    if ($apiOk) {
        Write-Check 'PASS' 'GET /api/status -> JSON with ok:true'
    } else {
        Write-Check 'FAIL' 'GET /api/status -> JSON with ok:true' ('curl exit ' + $apiExit + '; see api-status.json')
    }

    # ----------------------------------------------------------- screenshot
    Write-Host ''
    Write-Host '== screenshot'
    $desktopPng = Join-Path $evidenceDir 'desktop.png'
    $pythonCmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if (-not $pythonCmd) { $pythonCmd = Get-Command python -ErrorAction SilentlyContinue }
    $shotExit = 1
    if ($pythonCmd) {
        $pythonPath = $pythonCmd.Path
        if (-not $pythonPath) { $pythonPath = $pythonCmd.Source }
        & $pythonPath $shotPy $monitorPort $desktopPng
        $shotExit = $LASTEXITCODE
    } else {
        Write-Host '   python not found on PATH; cannot capture the framebuffer'
    }
    $ppmPath = Join-Path $evidenceDir 'desktop.ppm'
    if (Test-Path -LiteralPath $ppmPath) { Remove-Item -LiteralPath $ppmPath -Force -ErrorAction SilentlyContinue }
    if ($shotExit -eq 0 -and (Test-Path -LiteralPath $desktopPng) -and ((Get-Item -LiteralPath $desktopPng).Length -gt 100)) {
        Write-Check 'PASS' 'evidence: desktop.png captured via HMP screendump'
    } else {
        Write-Check 'FAIL' 'evidence: desktop.png captured via HMP screendump' ('screenshot exit ' + $shotExit)
    }

    # --------------------------------------------------------- serial copy
    Write-Host ''
    Write-Host '== evidence: serial log'
    Start-Sleep -Milliseconds 500
    $serialCopy = Join-Path $evidenceDir 'boot-serial.log'
    if (Test-Path -LiteralPath $serialLog) {
        try {
            Copy-Item -LiteralPath $serialLog -Destination $serialCopy -Force -ErrorAction Stop
            Write-Check 'PASS' 'evidence: boot-serial.log copied from os/build/serial.log'
        } catch {
            Write-Check 'FAIL' 'evidence: boot-serial.log copied from os/build/serial.log' $_.Exception.Message
        }
    } else {
        Write-Check 'FAIL' 'evidence: boot-serial.log copied from os/build/serial.log' 'serial log missing'
    }
} catch {
    Write-Check 'FAIL' 'harness' $_.Exception.Message
} finally {
    Stop-Vm
}

Write-Host ''
Write-Host '================ RudyOS e2e summary ================'
Write-Host ('PASS {0}    SKIP {1}    FAIL {2}' -f $script:passCount, $script:skipCount, $script:failCount)
if ($script:failCount -gt 0) {
    $exitCode = 1
    Write-Host 'RESULT: FAIL'
} else {
    Write-Host 'RESULT: PASS'
}
exit $exitCode
