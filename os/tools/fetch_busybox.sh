#!/usr/bin/env bash
# os/tools/fetch_busybox.sh -- install the pinned Alpine busybox-static binary
# that RudyOS 0.3.0 loads from raw disk LBA 2048.
#
# The verified artifact is Alpine busybox-static 1.36.1-r31 (musl), a static
# ELF64 x86-64 binary (1,025,960 bytes) with sha256
# 6d4ae568988ee24beb9dac4afdac4df67f90bbaed6ca47628da35ff5eb632a4c.
# The RudyOS ELF loader rejects PT_INTERP images, so the download is pinned and
# the static/no-interpreter contract is re-verified before the binary is
# installed as os/build/busybox. os/tools/build.sh then embeds it into the disk
# image at LBA 2048, which is what the 0.3.0 "real Linux binary from disk" demo
# needs.  Without that file the build still succeeds, but the image boots
# without /bin/busybox.
#
# Usage:
#   bash os/tools/fetch_busybox.sh            # keep an existing valid binary
#   bash os/tools/fetch_busybox.sh --force    # re-download and re-verify
#
# Environment overrides: BUSYBOX_VERSION, BUSYBOX_SHA256, BUSYBOX_BASE_URL.
set -euo pipefail

OS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$OS_DIR/build"
DEST="$BUILD_DIR/busybox"

VERSION="${BUSYBOX_VERSION:-1.36.1-r31}"
SHA256="${BUSYBOX_SHA256:-6d4ae568988ee24beb9dac4afdac4df67f90bbaed6ca47628da35ff5eb632a4c}"
BASE_URL="${BUSYBOX_BASE_URL:-https://dl-cdn.alpinelinux.org/alpine/v3.20/main/x86_64}"

FORCE=0
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=1 ;;
        -h|--help)
            printf '%s\n' \
                'usage: bash os/tools/fetch_busybox.sh [--force]' \
                '' \
                'Downloads Alpine busybox-static 1.36.1-r31 (pinned sha256),' \
                'verifies it is a static ELF64 x86-64 binary and installs it as' \
                'os/build/busybox for os/tools/build.sh to embed at LBA 2048.'
            exit 0
            ;;
        *)
            echo "fetch_busybox: unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

sha256_of() { sha256sum "$1" | awk '{print $1}'; }

if [ "$FORCE" -eq 0 ] && [ -f "$DEST" ]; then
    if [ "$(sha256_of "$DEST")" = "$SHA256" ]; then
        echo "busybox: pinned binary already present: $DEST"
        exit 0
    fi
    echo "busybox: existing $DEST does not match the pinned sha256; refetching" >&2
fi

apk="busybox-static-$VERSION.apk"
url="$BASE_URL/$apk"

if command -v curl >/dev/null 2>&1; then
    fetch() { curl -fsSL "$1" -o "$2"; }
elif command -v wget >/dev/null 2>&1; then
    fetch() { wget -qO "$2" "$1"; }
else
    echo "fetch_busybox: need curl or wget" >&2
    exit 2
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

mkdir -p "$BUILD_DIR"
echo "busybox: downloading $url"
fetch "$url" "$tmp/$apk"

mkdir -p "$tmp/root"
# Alpine ships the applet as bin/busybox.static inside this package (older
# releases used bin/busybox); the package is a plain gzipped tar.
tar -xzf "$tmp/$apk" -C "$tmp/root" 2>/dev/null || true

bb="$(find "$tmp/root" -type f \( -name busybox -o -name 'busybox.static' \) | head -n 1)"
if [ -z "$bb" ]; then
    echo "fetch_busybox: no busybox binary inside $apk" >&2
    exit 1
fi

got="$(sha256_of "$bb")"
if [ "$got" != "$SHA256" ]; then
    echo "fetch_busybox: sha256 mismatch for $bb" >&2
    echo "  expected $SHA256" >&2
    echo "  got      $got" >&2
    exit 1
fi

if command -v readelf >/dev/null 2>&1; then
    readelf -h "$bb" | grep -Eq 'Class:[[:space:]]+ELF64' \
        || { echo "fetch_busybox: not an ELF64 binary" >&2; exit 1; }
    readelf -h "$bb" | grep -Eq 'Machine:[[:space:]]+Advanced Micro Devices X86-64' \
        || { echo "fetch_busybox: not an x86-64 binary" >&2; exit 1; }
    if readelf -lW "$bb" | grep -q 'INTERP'; then
        echo "fetch_busybox: image has PT_INTERP; RudyOS needs a static binary" >&2
        exit 1
    fi
fi

install -m 0755 "$bb" "$DEST"
echo "busybox: installed $DEST"
echo "  version : $VERSION"
echo "  size    : $(wc -c < "$DEST") bytes"
echo "  sha256  : $SHA256"
