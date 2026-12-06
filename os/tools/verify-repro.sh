#!/usr/bin/env bash
# os/tools/verify-repro.sh -- prove two builds of the same tree are bit-identical.
#
# The kernel banner embeds __DATE__/__TIME__, so os/tools/build.sh pins
# SOURCE_DATE_EPOCH (default: the current commit time). This script builds
# twice with that same value, compares the kernel and disk-image hashes, and
# leaves the build manifest in os/build/evidence/checksums.txt.
#
# Usage: bash os/tools/verify-repro.sh
# Exit: 0 reproducible, 1 not reproducible, 2 precondition failed.
set -euo pipefail

OS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$OS_DIR/build"
EVIDENCE_DIR="$BUILD_DIR/evidence"

if [ ! -f "$OS_DIR/tools/build.sh" ]; then
    echo "verify-repro: missing $OS_DIR/tools/build.sh" >&2
    exit 2
fi

if [ -z "${SOURCE_DATE_EPOCH:-}" ]; then
    SOURCE_DATE_EPOCH="$(git -C "$(cd "$OS_DIR/.." && pwd)" log -1 --format=%ct 2>/dev/null || true)"
fi
if [ -z "${SOURCE_DATE_EPOCH:-}" ]; then
    echo "verify-repro: no git metadata; pinning SOURCE_DATE_EPOCH=0" >&2
    SOURCE_DATE_EPOCH=0
fi
export SOURCE_DATE_EPOCH

hash_of() { sha256sum "$1" | cut -d' ' -f1; }

echo "== reproducible build check (SOURCE_DATE_EPOCH=$SOURCE_DATE_EPOCH)"

echo '-- build 1'
bash "$OS_DIR/tools/build.sh" >/dev/null
img1="$(hash_of "$BUILD_DIR/rudyos.img")"
ker1="$(hash_of "$BUILD_DIR/kernel.bin")"

echo '-- build 2'
bash "$OS_DIR/tools/build.sh" >/dev/null
img2="$(hash_of "$BUILD_DIR/rudyos.img")"
ker2="$(hash_of "$BUILD_DIR/kernel.bin")"

mkdir -p "$EVIDENCE_DIR"
if [ -f "$BUILD_DIR/checksums.txt" ]; then
    cp -f "$BUILD_DIR/checksums.txt" "$EVIDENCE_DIR/checksums.txt"
fi

printf 'kernel.bin  %s (build 1)\n            %s (build 2)\n' "$ker1" "$ker2"
printf 'rudyos.img  %s (build 1)\n            %s (build 2)\n' "$img1" "$img2"

if [ "$img1" = "$img2" ] && [ "$ker1" = "$ker2" ]; then
    echo 'RESULT: reproducible'
    exit 0
fi
echo 'RESULT: NOT reproducible' >&2
exit 1
