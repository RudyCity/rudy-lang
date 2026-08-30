#!/usr/bin/env bash
#
# Build the Rudy compiler fuzzer with libFuzzer + ASan + UBSan.
#
# Requirements:
#   - Clang 14+ (libFuzzer is part of compiler-rt)
#   - Linux (macOS works too but is not exercised in CI)
#   - cmake, make, or just plain cc
#
# Usage:
#   ./fuzz/build.sh           # build only
#   ./fuzz/build.sh run 60    # build, then run for 60 seconds
#
# After a crash, libFuzzer writes a reproducer to ./crash-<hash>.
# To triage:
#   ./fuzz/compile_fuzzer crash-<hash>
# This re-runs the crash with full sanitiser output.

set -euo pipefail

FUZZ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$FUZZ_DIR/.." && pwd)"
BUILD_DIR="$FUZZ_DIR/build"
FUZZER_BIN="$BUILD_DIR/compile_fuzzer"

# Sanitizer flags. -O1 is the sweet spot: high enough for code
# layout to look like release, low enough that the source maps
# back accurately. -g adds debug info.
CC="${CC:-clang}"
CFLAGS_COMMON="-g -O1 -fno-omit-frame-pointer"
SANITIZER_FLAGS="-fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all"

# Build all .c files except main.c and repl.c — we don't link
# the standalone binary (main.c) or the bundler runtime
# (repl.c) into the fuzzer because the fuzzer provides its own
# main() via libFuzzer.
SRC_FILES=$(find "$ROOT_DIR/src" -name '*.c' \
            ! -name 'main.c' \
            ! -name 'repl.c' \
            | sort)

if [ -z "$SRC_FILES" ]; then
    echo "FATAL: no source files found under $ROOT_DIR/src"
    exit 1
fi

echo "==> Building fuzzer"
echo "    CC=$CC"
echo "    CFLAGS=$CFLAGS_COMMON $SANITIZER_FLAGS"
echo "    Sources: $(echo "$SRC_FILES" | wc -l) files"

mkdir -p "$BUILD_DIR"

# shellcheck disable=SC2086
"$CC" \
    $CFLAGS_COMMON \
    $SANITIZER_FLAGS \
    -I"$ROOT_DIR/include" \
    "$FUZZ_DIR/compile_fuzzer.c" \
    $SRC_FILES \
    -o "$FUZZER_BIN"

echo "==> Built $FUZZER_BIN"

# Optionally run the fuzzer for a bounded time.
if [ "${1:-}" = "run" ]; then
    SECONDS_LIMIT="${2:-60}"
    SEED_DIR="$FUZZ_DIR/seed"
    if [ ! -d "$SEED_DIR" ]; then
        echo "FATAL: seed directory not found: $SEED_DIR"
        exit 1
    fi
    echo "==> Running fuzzer for ${SECONDS_LIMIT}s with corpus in $SEED_DIR"
    "$FUZZER_BIN" "$SEED_DIR" \
        -max_total_time="$SECONDS_LIMIT" \
        -print_final_stats=1 \
        -artifact_prefix="$BUILD_DIR/"
fi
