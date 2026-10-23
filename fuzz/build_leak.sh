#!/usr/bin/env bash
#
# Build the deterministic leak driver (gcc + ASan/LSan, no libFuzzer).
#
# Why not reuse fuzz/build.sh: libFuzzer's exit report churns thousands
# of mutated inputs into a single leak count, which makes attribution
# impossible. leak_driver runs a FIXED corpus one process per snippet,
# so LeakSanitizer output is deterministic. See fuzz/leak_driver.c.
#
# Usage:
#   ./fuzz/build_leak.sh
#   ASAN_OPTIONS=detect_leaks=1 fuzz/build/leak_driver all
#
set -euo pipefail

FUZZ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$FUZZ_DIR/.." && pwd)"
BUILD_DIR="$FUZZ_DIR/build"
mkdir -p "$BUILD_DIR"

CC="${CC:-gcc-13}"
WARN_FLAGS="-g -O1 -fno-omit-frame-pointer"
SAN="-fsanitize=address,undefined"
INC="-I$ROOT_DIR/include -I$ROOT_DIR/third_party/quickjs -I$ROOT_DIR/third_party/llama.cpp/include -I$ROOT_DIR/third_party/llama.cpp/ggml/include"

# quickjs without instrumentation: not the probe target, compiles faster
for f in quickjs.c quickjs-libc.c libregexp.c libunicode.c dtoa.c; do
  if [ -f "$ROOT_DIR/third_party/quickjs/$f" ]; then
    "$CC" -O1 -D_GNU_SOURCE -DCONFIG_VERSION='"0.8.0"' \
      -I"$ROOT_DIR/third_party/quickjs" \
      -c "$ROOT_DIR/third_party/quickjs/$f" -o "$BUILD_DIR/$f.o" &
  fi
done
wait

SRC_FILES=$(find "$ROOT_DIR/src" -name '*.c' ! -name 'main.c' ! -name 'repl.c' | sort)
n=0
while read -r f; do
  out="$BUILD_DIR/${f#"$ROOT_DIR/"}.o"
  mkdir -p "$(dirname "$out")"
  "$CC" $WARN_FLAGS $SAN -D_GNU_SOURCE -DCONFIG_VERSION='"0.8.0"' $INC \
    -c "$f" -o "$out" &
  n=$((n+1))
  if [ $((n % 16)) -eq 0 ]; then wait; fi
done <<< "$SRC_FILES"
wait

QJS_OBJS=""
for f in quickjs.c quickjs-libc.c libregexp.c libunicode.c dtoa.c; do
  [ -f "$BUILD_DIR/$f.o" ] && QJS_OBJS="$QJS_OBJS $BUILD_DIR/$f.o"
done

# shellcheck disable=SC2086
"$CC" $SAN -g $INC -o "$BUILD_DIR/leak_driver" \
  "$FUZZ_DIR/leak_driver.c" "$FUZZ_DIR/stubs.c" \
  $(find "$BUILD_DIR" -path '*/src/*' -name '*.o') \
  $QJS_OBJS \
  -lm -lpthread -ldl

echo "==> Built $BUILD_DIR/leak_driver"
echo "    Run: ASAN_OPTIONS=detect_leaks=1 $BUILD_DIR/leak_driver all"
