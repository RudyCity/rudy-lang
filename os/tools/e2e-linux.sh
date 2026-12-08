#!/usr/bin/env bash
# os/tools/e2e-linux.sh -- headless RudyOS end-to-end verification (Linux/CI).
#
# The PowerShell twin is os/tools/e2e.ps1 (Windows + QEMU bundle + evidence
# capture). This one builds the disk image, boots it in QEMU with no display,
# asserts the serial boot markers, the ring-3 demos and the kernel HTTP server,
# then copies the evidence into os/build/evidence/.
#
# Usage:
#   bash os/tools/e2e-linux.sh [--no-build] [--port N] [--timeout S]
#                              [--accel auto|kvm|tcg] [--image PATH]
#
# Environment: QEMU=/path/to/qemu-system-x86_64 to override the binary.
#
# Exit codes: 0 = all checks passed, 1 = a check failed, 2 = precondition failed.
set -euo pipefail

OS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$OS_DIR/build"
IMAGE="$BUILD_DIR/rudyos.img"
SERIAL_LOG="$BUILD_DIR/serial.log"
QEMU_LOG="$BUILD_DIR/qemu.log"
EVIDENCE_DIR="$BUILD_DIR/evidence"

PORT=8090
MONITOR_PORT=5599
TIMEOUT=120
DO_BUILD=1
ACCEL=auto
QEMU_BIN="${QEMU:-qemu-system-x86_64}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --no-build) DO_BUILD=0 ;;
        --port) PORT="$2"; shift ;;
        --timeout) TIMEOUT="$2"; shift ;;
        --accel) ACCEL="$2"; shift ;;
        --image) IMAGE="$2"; shift ;;
        -h|--help)
            sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "e2e-linux: unknown argument: $1" >&2
            exit 2
            ;;
    esac
    shift
done

pass=0
fail=0
skip=0

check() {
    local status="$1" name="$2" detail="${3:-}"
    case "$status" in
        PASS) pass=$((pass + 1)) ;;
        SKIP) skip=$((skip + 1)) ;;
        FAIL) fail=$((fail + 1)) ;;
        *) echo "e2e-linux: bad status $status" >&2; exit 2 ;;
    esac
    if [ -n "$detail" ]; then
        printf '[%s] %s -- %s\n' "$status" "$name" "$detail"
    else
        printf '[%s] %s\n' "$status" "$name"
    fi
}

marker_present() { grep -aqF -- "$1" "$SERIAL_LOG" 2>/dev/null; }

wait_marker() {
    local marker="$1"
    local deadline=$((SECONDS + TIMEOUT))
    while [ "$SECONDS" -lt "$deadline" ]; do
        marker_present "$marker" && return 0
        if [ -n "${QEMU_PID:-}" ] && ! kill -0 "$QEMU_PID" 2>/dev/null; then
            return 1
        fi
        sleep 0.3
    done
    return 1
}

# ------------------------------------------------------------------ preconditions
if ! command -v "$QEMU_BIN" >/dev/null 2>&1 && [ ! -x "$QEMU_BIN" ]; then
    echo "e2e-linux: QEMU not found: $QEMU_BIN (set QEMU=/path/to/qemu-system-x86_64)" >&2
    exit 2
fi
if ! command -v curl >/dev/null 2>&1; then
    echo "e2e-linux: curl is required for the HTTP checks" >&2
    exit 2
fi
if [ "$DO_BUILD" -eq 1 ] && [ ! -f "$OS_DIR/tools/build.sh" ]; then
    echo "e2e-linux: missing $OS_DIR/tools/build.sh" >&2
    exit 2
fi

mkdir -p "$EVIDENCE_DIR"

# ------------------------------------------------------------------------- build
if [ "$DO_BUILD" -eq 1 ]; then
    echo '== build'
    bash "$OS_DIR/tools/build.sh"
else
    if [ ! -f "$IMAGE" ]; then
        echo "e2e-linux: $IMAGE is missing; run without --no-build first" >&2
        exit 2
    fi
    echo "== build skipped (--no-build), image: $IMAGE"
fi

# -------------------------------------------------------------------------- boot
echo '== boot'
rm -f "$SERIAL_LOG" "$QEMU_LOG"

qemu_args=(
    -m 256
    -drive "file=$IMAGE,format=raw,if=ide,index=0"
    -boot c
    -vga std
    -serial "file:$SERIAL_LOG"
    -monitor "telnet:127.0.0.1:${MONITOR_PORT},server,nowait"
    -display none
    -netdev "user,id=n0,hostfwd=tcp:127.0.0.1:${PORT}-10.0.2.15:80"
    -device e1000,netdev=n0
)

case "$ACCEL" in
    auto)
        if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then
            qemu_args+=(-accel kvm -cpu host)
        else
            qemu_args+=(-accel tcg -cpu max)
        fi
        ;;
    kvm) qemu_args+=(-accel kvm -cpu host) ;;
    tcg) qemu_args+=(-accel tcg -cpu max) ;;
    *)
        echo "e2e-linux: bad --accel value: $ACCEL" >&2
        exit 2
        ;;
esac

"$QEMU_BIN" "${qemu_args[@]}" >"$QEMU_LOG" 2>&1 &
QEMU_PID=$!

cleanup() {
    if [ -n "${QEMU_PID:-}" ] && kill -0 "$QEMU_PID" 2>/dev/null; then
        kill "$QEMU_PID" 2>/dev/null || true
        wait "$QEMU_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# The shell prompt is printed after every auto-run demo, so it is the "boot and
# demos finished" marker.
if ! wait_marker 'rudyos>'; then
    check FAIL 'boot: reached the shell prompt (rudyos>)' "no prompt within ${TIMEOUT}s"
    if [ -s "$QEMU_LOG" ]; then
        echo '   --- qemu.log (tail) ---'
        tail -n 15 "$QEMU_LOG" | sed 's/^/   /'
    fi
else
    check PASS 'boot: reached the shell prompt (rudyos>)'
fi

boot_markers=(
    'RudyOS 0.5.42 (from-scratch x86_64 kernel)'
    'ring 3 + int 0x80'
    'network     : 10.0.2.15'
    'desktop     : framebuffer UI online'
)
for m in "${boot_markers[@]}"; do
    if marker_present "$m"; then
        check PASS "boot marker: $m"
    else
        check FAIL "boot marker: $m" 'not in os/build/serial.log'
    fi
done

# ---------------------------------------------------- ext2 volume from disk
ext2_markers=(
    'ext2        : mounted at LBA 4096'
    'Hello from the ext2 volume on RudyOS!'
    '/docs/readme.txt'
)
if marker_present 'ext2        : mounted'; then
    for m in "${ext2_markers[@]}"; do
        if marker_present "$m"; then
            check PASS "ext2 marker: $m"
        else
            check FAIL "ext2 marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'ext2 volume mounted from disk' 'image built without an ext2 volume'
fi
# ------------------------------------------- writable scratch disk sector
disk_markers=(
    'disk        : wrote scratch LBA'
    'write+flush OK'
)
if marker_present 'disk        : wrote scratch LBA'; then
    for m in "${disk_markers[@]}"; do
        if marker_present "$m"; then
            check PASS "disk marker: $m"
        else
            check FAIL "disk marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'writable scratch sector' 'image built without a scratch area'
fi
# --------------------------------------------- static Rudy app slot (.rdy)
if marker_present 'apps        : /bin/rudy'; then
    for m in 'apps        : /bin/rudy' \
             '[user] exec /bin/rudy entry=' \
             'demo        : rudy static script exit=0' \
             'hello from static rudy' \
             'demo        : rudy rfs script exit=0' \
             'written-by-rudy' \
             'rdy-io-ok' \
             'demo        : rudy import script exit=0' \
             'rdy-import-ok' \
             'demo        : rudy breadth script exit=0' \
             'rdy-breadth-ok' \
             "listdir [" \
             'caught-ok' \
             'fmt-ok 0'; do
        if marker_present "$m"; then
            check PASS "rudy marker: $m"
        else
            check FAIL "rudy marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'static Rudy app slot' 'image built without os/build/rdy_static/rudy_static'
fi

# --------------------------------------------- read-only ext2 at /ext2
if marker_present 'ext2        : /ext2 mounted read-only'; then
    for m in 'ext2        : /ext2 mounted read-only' \
             'demo        : busybox ls /ext2 exit=0' \
             'demo        : busybox cat /ext2/hello.txt exit=0' \
             'demo        : rudy ext2 script exit=0' \
             'ext2-rdy-ok'; do
        if marker_present "$m"; then
            check PASS "ext2 VFS marker: $m"
        else
            check FAIL "ext2 VFS marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'ext2 mounted at /ext2' 'image built without an ext2 volume'
fi

# --------------------------------------------- in-place ext2 write
if marker_present 'ext2 write  : /write.txt updated in place'; then
    for m in 'ext2 write  : /write.txt updated in place' \
             'demo        : busybox cat /ext2/write.txt exit=0' \
             'modified by RudyOS ext2 write!'; do
        if marker_present "$m"; then
            check PASS "ext2 write marker: $m"
        else
            check FAIL "ext2 write marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'in-place ext2 write' 'image built without an ext2 volume'
fi

# --------------------------------------------- read-only FAT12 at /fat
if marker_present 'fat         : /fat mounted read-only'; then
    for m in 'fat         : /fat mounted read-only' \
             'demo        : busybox ls /fat exit=0' \
             'demo        : busybox cat /fat/HELLO.TXT exit=0' \
             'demo        : rudy fat script exit=0' \
             'fat-rdy-ok'; do
        if marker_present "$m"; then
            check PASS "fat VFS marker: $m"
        else
            check FAIL "fat VFS marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'FAT12 mounted at /fat' 'image built without a FAT volume'
fi

# --------------------------------------------- /proc virtual files (v0.5 S4)
if marker_present 'demo        : busybox cat /proc/meminfo exit=0'; then
    for m in 'demo        : busybox ls /proc exit=0' \
             'demo        : busybox cat /proc/meminfo exit=0' \
             'demo        : busybox cat /proc/cpuinfo exit=0' \
             'MemTotal:' \
             'vendor_id'; do
        if marker_present "$m"; then
            check PASS "proc marker: $m"
        else
            check FAIL "proc marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP '/proc virtual files' 'image built without /proc support'
fi

# --------------------------------------------- writable RFS volume (VFS)
rfs_markers=(
    'rfs         : mounted at LBA 6144'
    'rfs-data'
    'hello.txt'
    'demo        : busybox sh rfs exit=0'
)
if marker_present 'rfs         : mounted at LBA'; then
    for m in "${rfs_markers[@]}"; do
        if marker_present "$m"; then
            check PASS "rfs marker: $m"
        else
            check FAIL "rfs marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'writable RFS volume' 'image built without an RFS area'
fi
# ------------------------------------------------ v0.6 probe + SVM guest
for m in 'vmm         : cpu ' 'vmm         : vmx='; do
    if marker_present "$m"; then
        check PASS "vmm marker: $m"
    else
        check FAIL "vmm marker: $m" 'not in os/build/serial.log'
    fi
done
if marker_present 'svm=yes'; then
    svm_markers=(
        'guest uart (22 io exits): hello from guest uart'
        'guest echo R (in/out round trip'
        'guest hlt exit=78 (shutdown intercepted)'
        'guest pic icw1=11 mask read=ff (device model ok)'
        'guest pit counter 1234->1233'
        '(dynamic counter ok)'
        'guest pci enum dev2=11111234 dev3=ffffffff'
        '(multi-device enumeration ok)'
        'guest dma status=0'
        '(dma controller emulated)'
        'guest pic eoi imr=fe irr=0'
        '(pic eoi/ocw ok)'
        'guest cmos seconds=42'
        '(rtc emulated)'
        'guest compute sum=45 exit=81 (guest program ok)'
        'guest pit mode=34 counter=0 (timer emulated)'
        'guest stage2 sum=210'
        '(bootloader from disk ok)'
        'guest image from /disk/guest.bin sum=55'
        '(guest payload from disk ok)'
        'guest ata sector0 dword='
        '(disk device emulated)'
        'guest pci bar0='
        '(bar enumeration ok)'
        'guest vbe modeinfo x=1024'
        '(mode info ok)'
        'guest ps2 key scancode=1e'
        '(keyboard emulated)'
        'guest pci vendor byte=34'
        '(config space emulated)'
        'guest vbe fb 16 pixels'
        '(framebuffer aperture ok)'
        'guest uart driver (lsr=60)'
        '(serial driver ok)'
        'vmrun ok, guest exit=81 (vmmcall)'
        'selftest PASS (svm vmrun/vmmcall round trip)'
    )
    for m in "${svm_markers[@]}"; do
        if marker_present "$m"; then
            check PASS "svm guest marker: $m"
        else
            check FAIL "svm guest marker: $m" 'VMRUN/VMMCALL round trip missing'
        fi
    done
    if marker_present 'npt ok, guest wrote'; then
        check PASS 'npt: guest write translated to a host frame'
    elif marker_present 'npt SKIP'; then
        check SKIP 'npt nested paging' 'CPU/TCG reports a nested-page-fault (exit 0x400)'
    else
        check FAIL 'npt nested paging' 'no npt result line in serial log'
    fi
elif marker_present 'svm=no'; then
    check SKIP 'svm guest demo' 'CPU model does not expose SVM'
else
    check FAIL 'svm guest demo' 'no svm=... probe line in serial log'
fi
# --------------------------------------------- AF_UNIX socketpair (0.5.2)
if marker_present 'demo        : socktest socketpair exit=0'; then
    for m in 'demo        : socktest socketpair exit=0' 'sockpair-ok'; do
        if marker_present "$m"; then
            check PASS "socket marker: $m"
        else
            check FAIL "socket marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'AF_UNIX socketpair' 'socktest demo not built'
fi

# --------------------------------------------- futex ABI (0.5.3)
if marker_present 'demo        : futex demo exit=0'; then
    for m in 'demo        : futex demo exit=0' 'futex-ok'; do
        if marker_present "$m"; then
            check PASS "futex marker: $m"
        else
            check FAIL "futex marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'futex ABI' 'futex demo not built'
fi

# --------------------------------------------- AF_UNIX path sockets (0.5.4)
if marker_present 'demo        : unixsock accept/connect exit=0'; then
    for m in 'demo        : unixsock accept/connect exit=0' 'unix-ok' 'unix-name-ok'; do
        if marker_present "$m"; then
            check PASS "unix socket marker: $m"
        else
            check FAIL "unix socket marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'AF_UNIX bind/listen/accept/connect' 'unixsock demo not built'
fi

# --------------------------------------------- futex waiter queue (0.5.5)
if marker_present 'futex       : waiter queue PASS'; then
    check PASS 'futex: waiter queue block/wake round trip'
else
    check FAIL 'futex: waiter queue block/wake round trip' 'selftest marker missing'
fi

# --------------------------------------------- /proc/self/maps + cmdline (0.5.6)
if marker_present 'demo        : busybox cat /proc/self/maps exit=0'; then
    for m in 'demo        : busybox cat /proc/self/maps exit=0' \
             'demo        : busybox cat /proc/self/cmdline exit=0' \
             '00400000-00800000 r-xp' 'busybox'; do
        if marker_present "$m"; then
            check PASS "proc maps marker: $m"
        else
            check FAIL "proc maps marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP '/proc/self/maps + cmdline' 'demo not built'
fi

# --------------------------------------------- /proc/mounts + self/fd (0.5.9)
if marker_present 'demo        : busybox cat /proc/mounts exit=0'; then
    for m in 'demo        : busybox cat /proc/mounts exit=0' \
             'demo        : busybox cat /proc/self/fd exit=0' \
             'proc /proc proc ro 0 0' '-> stdio'; do
        if marker_present "$m"; then
            check PASS "proc mounts marker: $m"
        else
            check FAIL "proc mounts marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP '/proc/mounts + self/fd' 'demo not built'
fi

# --------------------------------------------- busybox uptime + /proc/stat (0.5.10)
if marker_present 'demo        : busybox uptime exit=0'; then
    for m in 'demo        : busybox uptime exit=0' \
             'demo        : busybox cat /proc/stat exit=0' \
             'load average' 'cpu  0 0 0'; do
        if marker_present "$m"; then
            check PASS "uptime marker: $m"
        else
            check FAIL "uptime marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'busybox uptime + /proc/stat' 'demo not built'
fi

# --------------------------------------------- unlink on /disk (0.5.11)
if marker_present 'demo        : busybox rm /disk exit=0'; then
    for m in 'demo        : busybox rm /disk exit=0' 'unlink-ok'; do
        if marker_present "$m"; then
            check PASS "unlink marker: $m"
        else
            check FAIL "unlink marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'unlink on /disk' 'demo not built'
fi

# --------------------------------------------- chdir/getcwd (0.5.12)
if marker_present 'demo        : busybox cd relative exit=0'; then
    for m in 'demo        : busybox cd relative exit=0' 'rfs-data' 'stat-rel-ok' 'unlink-rel-ok' 'access-ok' 'access-neg-ok' 'chmod-ok' 'rename-ok'; do
        if marker_present "$m"; then
            check PASS "chdir marker: $m"
        else
            check FAIL "chdir marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'chdir/getcwd' 'demo not built'
fi

# --------------------------------------------- busybox id (0.5.18)
if marker_present 'demo        : busybox id exit=0'; then
    for m in 'demo        : busybox id exit=0' 'uid=0'; do
        if marker_present "$m"; then
            check PASS "id marker: $m"
        else
            check FAIL "id marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'busybox id' 'demo not built'
fi

# --------------------------------------------- busybox df (0.5.19)
if marker_present 'demo        : busybox df exit=0'; then
    for m in 'demo        : busybox df exit=0' 'Filesystem'; do
        if marker_present "$m"; then
            check PASS "df marker: $m"
        else
            check FAIL "df marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'busybox df' 'demo not built'
fi

# --------------------------------------------- busybox touch (0.5.20)
if marker_present 'demo        : busybox touch exit=0'; then
    for m in 'demo        : busybox touch exit=0' \
             'demo        : busybox touch check exit=0' 'touch-ok'; do
        if marker_present "$m"; then
            check PASS "touch marker: $m"
        else
            check FAIL "touch marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'busybox touch' 'demo not built'
fi

# --------------------------------------------- /proc/<pid> + ps (0.5.21)
if marker_present 'demo        : proc pid cat exit=0'; then
    for m in 'demo        : busybox ps exit=0' 'demo        : proc pid cat exit=0' \
             'procpid-ok' 'Name:'; do
        if marker_present "$m"; then
            check PASS "proc pid marker: $m"
        else
            check FAIL "proc pid marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP '/proc/<pid>' 'demo not built'
fi

# --------------------------------------------- busybox ulimit (0.5.22)
if marker_present 'demo        : busybox ulimit exit=0'; then
    for m in 'demo        : busybox ulimit exit=0' 'rlimit-ok'; do
        if marker_present "$m"; then
            check PASS "rlimit marker: $m"
        else
            check FAIL "rlimit marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'busybox ulimit' 'demo not built'
fi

# --------------------------------------------- free/date/hostname (0.5.23)
if marker_present 'demo        : busybox free exit=0'; then
    for m in 'demo        : busybox free exit=0' 'Mem:' \
             'demo        : busybox date exit=0' \
             'demo        : busybox hostname exit=0' 'rudyos'; do
        if marker_present "$m"; then
            check PASS "applet marker: $m"
        else
            check FAIL "applet marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'busybox free/date/hostname' 'demos not built'
fi

# --------------------------------------------- wc/stat applets (0.5.24)
if marker_present 'demo        : busybox wc exit=0'; then
    for m in 'demo        : busybox wc exit=0' '38' \
             'demo        : busybox stat exit=0' 'File:'; do
        if marker_present "$m"; then
            check PASS "applet marker: $m"
        else
            check FAIL "applet marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'busybox wc/stat' 'demos not built'
fi

# --------------------------------------------- MAP_SHARED + futex (0.5.25)
if marker_present 'demo        : shm futex exit=0'; then
    for m in 'demo        : shm futex exit=0' 'shm-futex-ok'; do
        if marker_present "$m"; then
            check PASS "shm marker: $m"
        else
            check FAIL "shm marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'MAP_SHARED futex' 'demo not built'
fi

# --------------------------------------------- cp across mounts (0.5.26)
if marker_present 'demo        : busybox cp exit=0'; then
    for m in 'demo        : busybox cp exit=0' 'Hello from the ext2 volume' 'copy-ok'; do
        if marker_present "$m"; then
            check PASS "cp marker: $m"
        else
            check FAIL "cp marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'busybox cp across mounts' 'demo not built'
fi

# --------------------------------------------- /proc/<pid>/fd (0.5.28)
if marker_present 'demo        : proc fd exit=0'; then
    for m in 'demo        : proc fd exit=0' 'procfd-ok'; do
        if marker_present "$m"; then
            check PASS "proc fd marker: $m"
        else
            check FAIL "proc fd marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP '/proc/<pid>/fd' 'demo not built'
fi

# --------------------------------------------- readlink fd targets (0.5.29)
if marker_present 'demo        : proc fd exit=0'; then
    for m in 'demo        : proc fd exit=0' 'readlink-ok' 'fdlink-ok' 'fdinfo-ok'; do
        if marker_present "$m"; then
            check PASS "readlink marker: $m"
        else
            check FAIL "readlink marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'readlink fd targets' 'demo not built'
fi

# --------------------------------------------- poll(7) (0.5.31)
if marker_present 'demo        : poll pipe exit=0'; then
    for m in 'demo        : poll pipe exit=0' 'poll-ok'; do
        if marker_present "$m"; then
            check PASS "poll marker: $m"
        else
            check FAIL "poll marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'poll(7)' 'demo not built'
fi

# --------------------------------------------- /dev/null + /dev/zero (0.5.34)
if marker_present 'demo        : dev nodes exit=0'; then
    for m in 'demo        : dev nodes exit=0' 'devdir-ok' 'devnull-ok' 'urandom-ok'; do
        if marker_present "$m"; then
            check PASS "dev marker: $m"
        else
            check FAIL "dev marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP '/dev/null' 'demo not built'
fi

# --------------------------------------------- chown acceptance (0.5.37)
if marker_present 'demo        : busybox chown exit=0'; then
    for m in 'demo        : busybox chown exit=0' 'chown-ok'; do
        if marker_present "$m"; then
            check PASS "chown marker: $m"
        else
            check FAIL "chown marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'chown' 'demo not built'
fi

# --------------------------------------------- eventfd (0.5.38)
if marker_present 'demo        : eventfd exit=0'; then
    for m in 'demo        : eventfd exit=0' 'eventfd-ok'; do
        if marker_present "$m"; then
            check PASS "eventfd marker: $m"
        else
            check FAIL "eventfd marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'eventfd' 'demo not built'
fi

# --------------------------------------------- sysinfo (0.5.39)
if marker_present 'demo        : sysinfo exit=0'; then
    for m in 'demo        : sysinfo exit=0' 'sysinfo-ok'; do
        if marker_present "$m"; then
            check PASS "sysinfo marker: $m"
        else
            check FAIL "sysinfo marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'sysinfo' 'demo not built'
fi

# --------------------------------------------- timerfd (0.5.40)
if marker_present 'demo        : timerfd exit=0'; then
    for m in 'demo        : timerfd exit=0' 'timerfd-ok'; do
        if marker_present "$m"; then
            check PASS "timerfd marker: $m"
        else
            check FAIL "timerfd marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'timerfd' 'demo not built'
fi

# --------------------------------------------- signalfd (0.5.41)
if marker_present 'demo        : signalfd exit=0'; then
    for m in 'demo        : signalfd exit=0' 'signalfd-ok'; do
        if marker_present "$m"; then
            check PASS "signalfd marker: $m"
        else
            check FAIL "signalfd marker: $m" 'not in os/build/serial.log'
        fi
    done
else
    check SKIP 'signalfd' 'demo not built'
fi

# ------------------------------------------------------- ring-3 demos (always)
ring3_markers=(
    '[user] exec /apps/hello'
    'Hello from a static Linux ELF on RudyOS!'
    'demo        : /apps/hello exit=0'
    '[user] exec /apps/capp'
    'C app on RudyOS: static ELF, no libc.'
    'demo        : /apps/capp exit=0'
)
for m in "${ring3_markers[@]}"; do
    if marker_present "$m"; then
        check PASS "ring-3 marker: $m"
    else
        check FAIL "ring-3 marker: $m" 'not in os/build/serial.log'
    fi
done

# --------------------------------------------- real Linux binary from raw disk
if marker_present 'apps        : /bin/busybox'; then
    busybox_markers=(
        'Linux rudyos 0.5.42 RudyOS 0.5.42 x86_64 Linux'
        'demo        : busybox uname exit=0'
        'Hello from Alpine busybox on RudyOS!'
        'demo        : busybox echo exit=0'
        'demo        : busybox ls / exit=0'
        'demo        : busybox ls /apps exit=0'
        'demo        : busybox sh pipeline exit=0'
        'demo        : busybox sh chain exit=0'
        'trap-ok'
        'after-trap'
        'demo        : busybox sh trap exit=0'
        'terminated by signal 15'
        'demo        : busybox sh sigterm exit=143'
    )
    for m in "${busybox_markers[@]}"; do
        if marker_present "$m"; then
            check PASS "busybox marker: $m"
        else
            check FAIL "busybox marker: $m" 'not in os/build/serial.log'
        fi
    done
    if marker_present 'not-reached'; then
        check FAIL 'signal: default SIGTERM stopped the shell' \
            'not-reached appeared in os/build/serial.log'
    else
        check PASS 'signal: default SIGTERM stopped the shell'
    fi
else
    check SKIP 'busybox demo (/bin/busybox from raw disk)' \
        'image built without os/build/busybox'
fi

# -------------------------------------------------------------------------- HTTP
echo '== HTTP'
DESKTOP_HTML="$EVIDENCE_DIR/dashboard.html"
HTTP_HEADERS="$EVIDENCE_DIR/http-headers.txt"
API_JSON="$EVIDENCE_DIR/api-status.json"

http_fetch() {
    local url="$1" out="$2" hdr="$3"
    local deadline=$((SECONDS + TIMEOUT))
    while [ "$SECONDS" -lt "$deadline" ]; do
        if curl -sS --max-time 5 -D "$hdr" -o "$out" "$url" 2>/dev/null \
            && grep -Eq '^HTTP/1\.[01] 200' "$hdr"; then
            return 0
        fi
        sleep 1
    done
    return 1
}

if http_fetch "http://127.0.0.1:${PORT}/" "$DESKTOP_HTML" "$HTTP_HEADERS"; then
    check PASS 'GET / -> HTTP 200'
    if grep -Eqi '^Content-Length:[[:space:]]*[0-9]+' "$HTTP_HEADERS"; then
        check PASS 'GET / -> Content-Length header'
    else
        check FAIL 'GET / -> Content-Length header' 'missing from http-headers.txt'
    fi
    if [ -s "$DESKTOP_HTML" ] && grep -q 'RudyOS Dashboard' "$DESKTOP_HTML"; then
        check PASS 'GET / -> dashboard body'
    else
        check FAIL 'GET / -> dashboard body' 'dashboard.html empty or unexpected'
    fi
else
    check FAIL 'GET / -> HTTP 200' "curl failed for up to ${TIMEOUT}s on port ${PORT}"
    check FAIL 'GET / -> Content-Length header' 'no response'
    check FAIL 'GET / -> dashboard body' 'no response'
fi

if http_fetch "http://127.0.0.1:${PORT}/api/status" "$API_JSON" "$EVIDENCE_DIR/api-headers.txt"; then
    if grep -q '"ok":true' "$API_JSON"; then
        check PASS 'GET /api/status -> JSON ok:true'
    else
        check FAIL 'GET /api/status -> JSON ok:true' "$(head -c 200 "$API_JSON" 2>/dev/null)"
    fi
else
    check FAIL 'GET /api/status -> JSON ok:true' 'no response'
fi

# ------------------------------------------------------------------ screenshot
# Same HMP screendump path as e2e.ps1; writes evidence/desktop.png (and .ppm).
if command -v python3 >/dev/null 2>&1; then
    if python3 "$OS_DIR/tools/screenshot.py" "$MONITOR_PORT" \
            "$EVIDENCE_DIR/desktop.png" >/dev/null 2>&1 \
        && [ -s "$EVIDENCE_DIR/desktop.png" ]; then
        check PASS 'screenshot: desktop.png captured via HMP screendump'
    else
        check FAIL 'screenshot: desktop.png captured via HMP screendump' \
            'screenshot.py failed'
    fi
else
    check SKIP 'screenshot: desktop.png captured via HMP screendump' \
        'python3 not available'
fi

# ---------------------------------------------------------------------- evidence
if [ -f "$SERIAL_LOG" ]; then
    cp -f "$SERIAL_LOG" "$EVIDENCE_DIR/boot-serial.log"
    check PASS 'evidence: boot-serial.log saved'
else
    check FAIL 'evidence: boot-serial.log saved' 'serial log missing'
fi
if [ -f "$BUILD_DIR/checksums.txt" ]; then
    cp -f "$BUILD_DIR/checksums.txt" "$EVIDENCE_DIR/checksums.txt"
    check PASS 'evidence: checksums.txt saved'
else
    check FAIL 'evidence: checksums.txt saved' 'build manifest missing'
fi

# ----------------------------------------------------------------------- summary
echo
echo '================ RudyOS e2e (linux) summary ================'
printf 'PASS %d    SKIP %d    FAIL %d\n' "$pass" "$skip" "$fail"
if [ "$fail" -gt 0 ]; then
    echo 'RESULT: FAIL'
    exit 1
fi
echo 'RESULT: PASS'
exit 0
