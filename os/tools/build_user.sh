#!/usr/bin/env bash
# os/tools/build_user.sh -- build the RudyOS userland demo ELF(s).
#
# Usage (from the repo root, inside WSL Ubuntu):
#     bash os/tools/build_user.sh
#
# Produces:
#     os/build/hello.elf      ELF64 ET_EXEC, raw Linux syscalls, entry _start
#     os/build/user_blob.c    deterministic C blob: hello_elf[] / hello_elf_len
#     os/build/capp.elf       optional C demo (same loader constraints)
#     os/build/capp_blob.c    deterministic C blob: capp_elf[] / capp_elf_len
#
# Loader contract enforced here (RudyOS USER_BASE): all PT_LOAD segments have
# vaddr >= 0x400000, one PT_LOAD sits exactly at 0x400000, entry is 0x400xxx,
# no PT_INTERP and no dynamic section.  A plain `ld -Ttext=0x400000` layout
# would additionally emit the ELF headers as a PT_LOAD at 0x3ff000, which the
# RudyOS loader rejects, so both binaries link through os/user/user.ld
# (single RX PT_LOAD mapped at 0x400000, headers not mapped).
#
# Non-alloc sections are stripped (objcopy --strip-all) to shrink the embedded
# blobs; the script asserts the program headers are unchanged by stripping.
#
# The verified ELF is also executed natively on this host (Linux/WSL) to prove
# it is a legitimate Linux binary; exact stdout + exit code are saved in
# os/build/*.stdout.
#
# This script deliberately does NOT run os/tools/build.sh, QEMU, or touch the
# kernel; it only builds userland artifacts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$OS_DIR/.." && pwd)"
BUILD_DIR="$OS_DIR/build"
USER_DIR="$OS_DIR/user"
LDSCRIPT="$USER_DIR/user.ld"

AS=${AS:-as}
LD=${LD:-ld}
READELF=${READELF:-readelf}
OBJDUMP=${OBJDUMP:-objdump}
OBJCOPY=${OBJCOPY:-objcopy}
CC=${CC:-gcc}
RUDY=${RUDY:-$REPO_ROOT/build-wsl-gcc/rudy}

# Prefer the Rudy implementation of the blob emitter. Clean checkouts (CI, the
# Docker builder stage) have no interpreter yet; the POSIX shell bootstrap tool
# emits the same bytes and keeps Python out of the pipeline entirely.
if [ -x "$RUDY" ] && "$RUDY" --version >/dev/null 2>&1; then
    EMIT_BLOB=("$RUDY" "$SCRIPT_DIR/emit_blob.rdy")
else
    EMIT_BLOB=(sh "$SCRIPT_DIR/emit_blob.sh")
    echo "build_user: note: no usable Rudy interpreter at $RUDY; using the POSIX bootstrap tool" >&2
fi

TEXT_BASE=0x400000
TEXT_BASE_DEC=$((TEXT_BASE))
ENTRY_SYM=_start

fail() {
    echo "build_user: ERROR: $*" >&2
    exit 1
}

[ -f "$LDSCRIPT" ] || fail "missing linker script $LDSCRIPT"

# ---------------------------------------------------------------------------
# verify_elf <path> <label>
#   ELF64, x86-64, ET_EXEC, entry 0x400xxx, no PT_INTERP, no vaddr below
#   USER_BASE and a PT_LOAD whose virtual address is exactly 0x400000.
# ---------------------------------------------------------------------------
verify_elf() {
    local elf="$1" label="$2" mode="${3:-strict}"
    local hdr entry loads base_padded vaddr

    [ -f "$elf" ] || fail "$label: missing $elf"
    hdr="$("$READELF" -h "$elf")"
    base_padded="$(printf '0x%016x' "$TEXT_BASE")"

    echo "$hdr" | grep -Eq 'Class:[[:space:]]+ELF64' \
        || fail "$label: not ELF64"
    echo "$hdr" | grep -Eq 'Machine:[[:space:]]+Advanced Micro Devices X86-64' \
        || fail "$label: not x86-64"
    echo "$hdr" | grep -Eq 'Type:[[:space:]]+EXEC' \
        || fail "$label: not ET_EXEC (static, non-PIE required)"

    entry="$(echo "$hdr" | sed -n 's/.*Entry point address:[[:space:]]*//p' | tr -d '[:space:]')"
    if [ "$mode" = "loose" ]; then
        # Larger programs (the desktop compositor) put _start past 0x400fff;
        # the kernel jumps to e_entry, so any address inside the image window
        # is valid as long as the ELF is ET_EXEC and the PT_LOADs start at
        # USER_BASE.
        local entry_dec=$((16#${entry#0x}))
        if [ "$entry_dec" -lt "$TEXT_BASE_DEC" ] || [ "$entry_dec" -ge $((0x8000000)) ]; then
            fail "$label: entry point $entry outside the user image window"
        fi
    else
        case "$entry" in
            0x400[0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]) ;;
            *) fail "$label: entry point $entry is not in 0x400xxx" ;;
        esac
    fi

    if "$READELF" -lW "$elf" | grep -q 'INTERP'; then
        fail "$label: unexpected PT_INTERP program header (must be static)"
    fi

    loads="$("$READELF" -lW "$elf" | awk '$1 == "LOAD"')"
    [ -n "$loads" ] || fail "$label: no PT_LOAD segment"

    while read -r vaddr; do
        [ -n "$vaddr" ] || continue
        if [ "$((16#${vaddr#0x}))" -lt "$TEXT_BASE_DEC" ]; then
            fail "$label: PT_LOAD vaddr $vaddr is below USER_BASE $base_padded"
        fi
    done < <("$READELF" -lW "$elf" | awk '$1 == "LOAD" { print $3 }')

    if ! "$READELF" -lW "$elf" | awk -v base="$base_padded" '
            $1 == "LOAD" && $3 == base { found = 1 }
            END { exit(found ? 0 : 1) }
        '; then
        fail "$label: no PT_LOAD with vaddr $base_padded"
    fi

    echo "$loads" | sed 's/^/   /'
}

# ---------------------------------------------------------------------------
# strip_alloc_sections <path> <label>
#   Strip symbols/comment sections, then prove the program headers are intact.
# ---------------------------------------------------------------------------
strip_alloc_sections() {
    local elf="$1" label="$2" before after
    before="$("$READELF" -lW "$elf")"
    "$OBJCOPY" --strip-all "$elf" "$elf.stripped"
    mv -f "$elf.stripped" "$elf"
    after="$("$READELF" -lW "$elf")"
    [ "$before" = "$after" ] || fail "$label: stripping changed program headers"
    echo "   stripped size: $(stat -c %s "$elf") bytes (program headers unchanged)"
}

# ---------------------------------------------------------------------------
# run_native <elf> <label> -- prove the ELF is a real Linux program.
# ---------------------------------------------------------------------------
run_native() {
    local elf="$1" label="$2"
    local stdout="$BUILD_DIR/$label.stdout"
    local stderr="$BUILD_DIR/$label.stderr"
    local status

    if [ "$(uname -s)" != "Linux" ]; then
        echo "   native run: skipped (host is $(uname -s), needs Linux/WSL)"
        return 0
    fi

    set +e
    "$elf" >"$stdout" 2>"$stderr"
    status=$?
    set -e

    echo "   native run (WSL Linux): exit code $status"
    echo "   --- stdout begin ---"
    cat "$stdout"
    echo "   --- stdout end ---"
    if [ -s "$stderr" ]; then
        echo "   stderr:" >&2
        cat "$stderr" >&2
    fi
    echo "   stdout saved to: $stdout"
    [ "$status" -eq 0 ] || fail "$label: native run exited with $status"
}

# ---------------------------------------------------------------------------
# emit_blob <elf> <out.c> <prefix>
# ---------------------------------------------------------------------------
emit_blob() {
    "${EMIT_BLOB[@]}" "$1" "$2" "$3"
}

echo "== [1/6] assemble os/user/hello.S"
"$AS" --64 -o "$BUILD_DIR/hello.o" "$USER_DIR/hello.S"

echo "== [2/6] link static ET_EXEC through os/user/user.ld (base $TEXT_BASE)"
"$LD" -static -nostdlib -e "$ENTRY_SYM" -T "$LDSCRIPT" \
    -o "$BUILD_DIR/hello.elf" "$BUILD_DIR/hello.o"

echo "== [3/6] readelf / objdump verification"
echo "   file: $BUILD_DIR/hello.elf ($(stat -c %s "$BUILD_DIR/hello.elf") bytes)"
"$READELF" -h "$BUILD_DIR/hello.elf" | sed -n \
    -e 's/^[[:space:]]*Class:[[:space:]]*/   Class:/p' \
    -e 's/^[[:space:]]*Data:[[:space:]]*/   Data:/p' \
    -e 's/^[[:space:]]*Type:[[:space:]]*/   Type:/p' \
    -e 's/^[[:space:]]*Machine:[[:space:]]*/   Machine:/p' \
    -e 's/^[[:space:]]*Entry point address:[[:space:]]*/   Entry:/p'
verify_elf "$BUILD_DIR/hello.elf" "hello.elf"

echo "   program headers:"
"$READELF" -lW "$BUILD_DIR/hello.elf" | awk '$1 == "LOAD" || $1 == "INTERP" || $1 == "DYNAMIC" || $1 == "GNU_STACK"'

echo "   entry disassembly:"
"$OBJDUMP" -d --no-show-raw-insn "$BUILD_DIR/hello.elf" \
    | sed -n '/<_start>:/,/^$/p' | head -n 20

echo "== [4/6] strip non-alloc sections"
strip_alloc_sections "$BUILD_DIR/hello.elf" "hello.elf"

echo "== [5/6] run the ELF natively"
run_native "$BUILD_DIR/hello.elf" "hello"

echo "== [6/6] deterministic blob for the kernel"
emit_blob "$BUILD_DIR/hello.elf" "$BUILD_DIR/user_blob.c" "hello"

# ---------------------------------------------------------------------------
# Optional stretch: a C program built with -nostdlib against a tiny self-
# contained libc header, proving C apps work on the same loader path.
# ---------------------------------------------------------------------------
if [ -f "$USER_DIR/capp.c" ] && [ -f "$USER_DIR/mini_libc.h" ]; then
    echo "== [stretch] build os/user/capp.c (C, no libc)"
    "$CC" -nostdlib -static -no-pie -fno-stack-protector -O2 \
        -fno-asynchronous-unwind-tables \
        -Wl,-e,"$ENTRY_SYM" -Wl,-T,"$LDSCRIPT" -Wl,--build-id=none \
        -o "$BUILD_DIR/capp.elf" "$USER_DIR/capp.c"
    echo "   file: $BUILD_DIR/capp.elf ($(stat -c %s "$BUILD_DIR/capp.elf") bytes)"
    verify_elf "$BUILD_DIR/capp.elf" "capp.elf"
    strip_alloc_sections "$BUILD_DIR/capp.elf" "capp.elf"
    run_native "$BUILD_DIR/capp.elf" "capp"
    emit_blob "$BUILD_DIR/capp.elf" "$BUILD_DIR/capp_blob.c" "capp"

if [ -f "$USER_DIR/socktest.c" ] && [ -f "$USER_DIR/mini_libc.h" ]; then
    echo "== [v0.6] build os/user/socktest.c (AF_UNIX socketpair)"
    "$CC" -nostdlib -static -no-pie -fno-stack-protector -O2 \
        -fno-asynchronous-unwind-tables \
        -Wl,-e,"$ENTRY_SYM" -Wl,-T,"$LDSCRIPT" -Wl,--build-id=none \
        -o "$BUILD_DIR/socktest.elf" "$USER_DIR/socktest.c"
    echo "   file: $BUILD_DIR/socktest.elf ($(stat -c %s "$BUILD_DIR/socktest.elf") bytes)"
    verify_elf "$BUILD_DIR/socktest.elf" "socktest.elf"
    strip_alloc_sections "$BUILD_DIR/socktest.elf" "socktest.elf"
    run_native "$BUILD_DIR/socktest.elf" "socktest"
    emit_blob "$BUILD_DIR/socktest.elf" "$BUILD_DIR/socktest_blob.c" "socktest"

if [ -f "$USER_DIR/futex.c" ] && [ -f "$USER_DIR/mini_libc.h" ]; then
    echo "== [v0.6] build os/user/futex.c (FUTEX_WAIT/WAKE)"
    "$CC" -nostdlib -static -no-pie -fno-stack-protector -O2 \
        -fno-asynchronous-unwind-tables \
        -Wl,-e,"$ENTRY_SYM" -Wl,-T,"$LDSCRIPT" -Wl,--build-id=none \
        -o "$BUILD_DIR/futex.elf" "$USER_DIR/futex.c"
    echo "   file: $BUILD_DIR/futex.elf ($(stat -c %s "$BUILD_DIR/futex.elf") bytes)"
    verify_elf "$BUILD_DIR/futex.elf" "futex.elf"
    strip_alloc_sections "$BUILD_DIR/futex.elf" "futex.elf"
    run_native "$BUILD_DIR/futex.elf" "futex"
    emit_blob "$BUILD_DIR/futex.elf" "$BUILD_DIR/futex_blob.c" "futex"

if [ -f "$USER_DIR/unixsock.c" ] && [ -f "$USER_DIR/mini_libc.h" ]; then
    echo "== [v0.6] build os/user/unixsock.c (AF_UNIX bind/listen/accept/connect)"
    "$CC" -nostdlib -static -no-pie -fno-stack-protector -O2 \
        -fno-asynchronous-unwind-tables \
        -Wl,-e,"$ENTRY_SYM" -Wl,-T,"$LDSCRIPT" -Wl,--build-id=none \
        -o "$BUILD_DIR/unixsock.elf" "$USER_DIR/unixsock.c"
    echo "   file: $BUILD_DIR/unixsock.elf ($(stat -c %s "$BUILD_DIR/unixsock.elf") bytes)"
    verify_elf "$BUILD_DIR/unixsock.elf" "unixsock.elf"
    strip_alloc_sections "$BUILD_DIR/unixsock.elf" "unixsock.elf"
    if rm -f /tmp/rudy.sock 2>/dev/null; then NATIVE_SOCK=1; else NATIVE_SOCK=0; fi
    if [ "$NATIVE_SOCK" -eq 1 ]; then
        run_native "$BUILD_DIR/unixsock.elf" "unixsock"
    else
        echo "   native unixsock test skipped (stale /tmp/rudy.sock owned by another user)"
    fi
    emit_blob "$BUILD_DIR/unixsock.elf" "$BUILD_DIR/unixsock_blob.c" "unixsock"

if [ -f "$USER_DIR/polltest.c" ] && [ -f "$USER_DIR/mini_libc.h" ]; then
    echo "== [v0.6] build os/user/polltest.c (poll)"
    "$CC" -nostdlib -static -no-pie -fno-stack-protector -O2 \
        -fno-asynchronous-unwind-tables \
        -Wl,-e,"$ENTRY_SYM" -Wl,-T,"$LDSCRIPT" -Wl,--build-id=none \
        -o "$BUILD_DIR/polltest.elf" "$USER_DIR/polltest.c"
    echo "   file: $BUILD_DIR/polltest.elf ($(stat -c %s "$BUILD_DIR/polltest.elf") bytes)"
    verify_elf "$BUILD_DIR/polltest.elf" "polltest.elf"
    strip_alloc_sections "$BUILD_DIR/polltest.elf" "polltest.elf"
    emit_blob "$BUILD_DIR/polltest.elf" "$BUILD_DIR/polltest_blob.c" "polltest"

if [ -f "$USER_DIR/eventfdt.c" ] && [ -f "$USER_DIR/mini_libc.h" ]; then
    echo "== [v0.6] build os/user/eventfdt.c (eventfd)"
    "$CC" -nostdlib -static -no-pie -fno-stack-protector -O2 \
        -fno-asynchronous-unwind-tables \
        -Wl,-e,"$ENTRY_SYM" -Wl,-T,"$LDSCRIPT" -Wl,--build-id=none \
        -o "$BUILD_DIR/eventfdt.elf" "$USER_DIR/eventfdt.c"
    echo "   file: $BUILD_DIR/eventfdt.elf ($(stat -c %s "$BUILD_DIR/eventfdt.elf") bytes)"
    verify_elf "$BUILD_DIR/eventfdt.elf" "eventfdt.elf"
    strip_alloc_sections "$BUILD_DIR/eventfdt.elf" "eventfdt.elf"
    emit_blob "$BUILD_DIR/eventfdt.elf" "$BUILD_DIR/eventfdt_blob.c" "eventfdt"

if [ -f "$USER_DIR/sysinfot.c" ] && [ -f "$USER_DIR/mini_libc.h" ]; then
    echo "== [v0.6] build os/user/sysinfot.c (sysinfo)"
    "$CC" -nostdlib -static -no-pie -fno-stack-protector -O2 \
        -fno-asynchronous-unwind-tables \
        -Wl,-e,"$ENTRY_SYM" -Wl,-T,"$LDSCRIPT" -Wl,--build-id=none \
        -o "$BUILD_DIR/sysinfot.elf" "$USER_DIR/sysinfot.c"
    echo "   file: $BUILD_DIR/sysinfot.elf ($(stat -c %s "$BUILD_DIR/sysinfot.elf") bytes)"
    verify_elf "$BUILD_DIR/sysinfot.elf" "sysinfot.elf"
    strip_alloc_sections "$BUILD_DIR/sysinfot.elf" "sysinfot.elf"
    emit_blob "$BUILD_DIR/sysinfot.elf" "$BUILD_DIR/sysinfot_blob.c" "sysinfot"

if [ -f "$USER_DIR/timerfdt.c" ] && [ -f "$USER_DIR/mini_libc.h" ]; then
    echo "== [v0.6] build os/user/timerfdt.c (timerfd)"
    "$CC" -nostdlib -static -no-pie -fno-stack-protector -O2 \
        -fno-asynchronous-unwind-tables \
        -Wl,-e,"$ENTRY_SYM" -Wl,-T,"$LDSCRIPT" -Wl,--build-id=none \
        -o "$BUILD_DIR/timerfdt.elf" "$USER_DIR/timerfdt.c"
    echo "   file: $BUILD_DIR/timerfdt.elf ($(stat -c %s "$BUILD_DIR/timerfdt.elf") bytes)"
    verify_elf "$BUILD_DIR/timerfdt.elf" "timerfdt.elf"
    strip_alloc_sections "$BUILD_DIR/timerfdt.elf" "timerfdt.elf"
    emit_blob "$BUILD_DIR/timerfdt.elf" "$BUILD_DIR/timerfdt_blob.c" "timerfdt"

if [ -f "$USER_DIR/signalfdt.c" ] && [ -f "$USER_DIR/mini_libc.h" ]; then
    echo "== [v0.6] build os/user/signalfdt.c (signalfd)"
    "$CC" -nostdlib -static -no-pie -fno-stack-protector -O2 \
        -fno-asynchronous-unwind-tables \
        -Wl,-e,"$ENTRY_SYM" -Wl,-T,"$LDSCRIPT" -Wl,--build-id=none \
        -o "$BUILD_DIR/signalfdt.elf" "$USER_DIR/signalfdt.c"
    echo "   file: $BUILD_DIR/signalfdt.elf ($(stat -c %s "$BUILD_DIR/signalfdt.elf") bytes)"
    verify_elf "$BUILD_DIR/signalfdt.elf" "signalfdt.elf"
    strip_alloc_sections "$BUILD_DIR/signalfdt.elf" "signalfdt.elf"
    emit_blob "$BUILD_DIR/signalfdt.elf" "$BUILD_DIR/signalfdt_blob.c" "signalfdt"
else
    echo "== [v0.6] skipped (os/user/signalfdt.c not present)"
fi

else
    echo "== [v0.6] skipped (os/user/timerfdt.c not present)"
fi

else
    echo "== [v0.6] skipped (os/user/sysinfot.c not present)"
fi

else
    echo "== [v0.6] skipped (os/user/eventfdt.c not present)"
fi

else
    echo "== [v0.6] skipped (os/user/polltest.c not present)"
fi


if [ -f "$USER_DIR/shmfutex.c" ] && [ -f "$USER_DIR/mini_libc.h" ]; then
    echo "== [v0.6] build os/user/shmfutex.c (MAP_SHARED + futex)"
    "$CC" -nostdlib -static -no-pie -fno-stack-protector -O2 \
        -fno-asynchronous-unwind-tables \
        -Wl,-e,"$ENTRY_SYM" -Wl,-T,"$LDSCRIPT" -Wl,--build-id=none \
        -o "$BUILD_DIR/shmfutex.elf" "$USER_DIR/shmfutex.c"
    echo "   file: $BUILD_DIR/shmfutex.elf ($(stat -c %s "$BUILD_DIR/shmfutex.elf") bytes)"
    verify_elf "$BUILD_DIR/shmfutex.elf" "shmfutex.elf"
    strip_alloc_sections "$BUILD_DIR/shmfutex.elf" "shmfutex.elf"
    emit_blob "$BUILD_DIR/shmfutex.elf" "$BUILD_DIR/shmfutex_blob.c" "shmfutex"
else
    echo "== [v0.6] skipped (os/user/shmfutex.c not present)"
fi

else
    echo "== [v0.6] skipped (os/user/unixsock.c not present)"
fi

else
    echo "== [v0.6] skipped (os/user/futex.c not present)"
fi

else
    echo "== [v0.6] skipped (os/user/socktest.c not present)"
fi

else
    echo "== [stretch] skipped (os/user/capp.c not present)"
fi

# ---------------------------------------------------------------------------
# Ring-3 desktop compositor: a normal userland ELF that owns the framebuffer
# through the RDY_SYS_* ABI (os/include/rudyos_uapi.h).  It is NOT run natively
# on the host on purpose: it issues RudyOS-only syscalls and expects the kernel
# to map the framebuffer for it.
# ---------------------------------------------------------------------------
if [ -f "$USER_DIR/desktop.c" ]; then
    echo "== [desktop] build os/user/desktop.c (C, no libc, RDY_SYS_* ABI)"
    "$CC" -nostdlib -static -no-pie -fno-stack-protector -fno-builtin -O2 \
        -fno-asynchronous-unwind-tables \
        -I"$OS_DIR/include" \
        -Wl,-e,"$ENTRY_SYM" -Wl,-T,"$LDSCRIPT" -Wl,--build-id=none \
        -o "$BUILD_DIR/desktop.elf" "$USER_DIR/desktop.c"
    echo "   file: $BUILD_DIR/desktop.elf ($(stat -c %s "$BUILD_DIR/desktop.elf") bytes)"
    verify_elf "$BUILD_DIR/desktop.elf" "desktop.elf"
    strip_alloc_sections "$BUILD_DIR/desktop.elf" "desktop.elf"
    emit_blob "$BUILD_DIR/desktop.elf" "$BUILD_DIR/desktop_blob.c" "desktop"
else
    echo "== [desktop] skipped (os/user/desktop.c not present)"
fi

echo
echo "user build ok:"
ls -l "$BUILD_DIR/hello.elf" "$BUILD_DIR/user_blob.c" \
       "$BUILD_DIR/capp.elf" "$BUILD_DIR/capp_blob.c" 2>/dev/null || true
