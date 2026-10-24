#!/usr/bin/env bash
#
# Link the deterministic rmdl model-loader leak driver, REUSING the
# ASan/LSan object files produced by ./fuzz/build_leak.sh (run that
# first). Keeps one shared object cache for both leak drivers; see
# fuzz/leak_driver_rmdl.c for what the probe measures.
#
# Usage:
#   ./fuzz/build_leak.sh            # once: build the .o cache
#   ./fuzz/build_leak_rmdl.sh       # then: link leak_driver_rmdl
#   ASAN_OPTIONS=detect_leaks=1 fuzz/build/leak_driver_rmdl all
#
set -euo pipefail

FUZZ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$FUZZ_DIR/.." && pwd)"
BUILD_DIR="$FUZZ_DIR/build"

if [ ! -d "$BUILD_DIR/src" ]; then
  echo "error: $BUILD_DIR/src not found - run ./fuzz/build_leak.sh first" >&2
  exit 1
fi

CC="${CC:-gcc-13}"
SAN="-fsanitize=address,undefined"
INC="-I$ROOT_DIR/include -I$ROOT_DIR/third_party/quickjs -I$ROOT_DIR/third_party/llama.cpp/include -I$ROOT_DIR/third_party/llama.cpp/ggml/include"

QJS_OBJS=""
for f in quickjs.c quickjs-libc.c libregexp.c libunicode.c dtoa.c; do
  [ -f "$BUILD_DIR/$f.o" ] && QJS_OBJS="$QJS_OBJS $BUILD_DIR/$f.o"
done

# shellcheck disable=SC2086
"$CC" $SAN -g $INC -o "$BUILD_DIR/leak_driver_rmdl" \
  "$FUZZ_DIR/leak_driver_rmdl.c" "$FUZZ_DIR/stubs.c" \
  $(find "$BUILD_DIR" -path '*/src/*' -name '*.o') \
  $QJS_OBJS \
  -lm -lpthread -ldl

echo "==> Built $BUILD_DIR/leak_driver_rmdl"
