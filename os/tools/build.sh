#!/bin/bash
# RudyOS build driver. Run inside WSL:
#   wsl -d Ubuntu bash /mnt/g/project/rudy-lang/os/tools/build.sh
set -euo pipefail

OS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$OS_DIR/build"
INCLUDE="$OS_DIR/include"
mkdir -p "$BUILD"

CC=${CC:-gcc}
LD=${LD:-ld}
AS=${AS:-as}
OBJCOPY=${OBJCOPY:-objcopy}
# The image assembler and blob emitter have a Rudy implementation (preferred,
# tools/*.rdy) and a Python reference implementation (tools/*.py).  Clean
# checkouts (CI and the Docker build stage) have no interpreter built, so fall
# back to Python there instead of failing the build.
RUDY=${RUDY:-$(cd "$OS_DIR/.." && pwd)/build-wsl-gcc/rudy}
# An interpreter from another distro can exist but fail to start (glibc
# mismatch); probe it instead of trusting the file bit.
if [ -x "$RUDY" ] && "$RUDY" --version >/dev/null 2>&1; then
  EMIT_BLOB=("$RUDY" "$OS_DIR/tools/emit_blob.rdy")
  IMAGE_TOOL=("$RUDY" "$OS_DIR/tools/image.rdy")
elif command -v python3 >/dev/null 2>&1 && [ -f "$OS_DIR/tools/emit_blob.py" ]; then
  EMIT_BLOB=(python3 "$OS_DIR/tools/emit_blob.py")
  IMAGE_TOOL=(python3 "$OS_DIR/tools/image.py")
  echo "build.sh: rudy interpreter unusable at $RUDY; using the Python tool implementations" >&2
else
  echo "build.sh: error: no tool runner (need \$RUDY or python3 + tools/*.py)" >&2
  exit 1
fi

KCFLAGS=(-m64 -ffreestanding -fno-pie -fno-pic -mno-red-zone -mcmodel=small
         -fno-stack-protector -fno-builtin -fno-asynchronous-unwind-tables
         -O2 -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare
         -I"$INCLUDE" -I"$BUILD")

echo "== [0/4] app image layout"
APP_ARGS=()
if [ -f "$BUILD/busybox" ]; then
  APP_BYTES=$(stat -c %s "$BUILD/busybox")
  APP_SECTORS=$(( (APP_BYTES + 511) / 512 ))
  cat > "$BUILD/app_image.h" <<EOF
#define APP_IMAGE_LBA 2048
#define APP_IMAGE_SECTORS $APP_SECTORS
EOF
  APP_ARGS=(--app "$BUILD/busybox")
  echo "   busybox: $APP_BYTES bytes -> LBA 2048, $APP_SECTORS sectors"
else
  cat > "$BUILD/app_image.h" <<EOF
#define APP_IMAGE_LBA 0
#define APP_IMAGE_SECTORS 0
EOF
  echo "   no os/build/busybox; app image disabled"
fi

echo "== [1/4] kernel"
OBJS=()
for src in "$OS_DIR"/kernel/*.c; do
  obj="$BUILD/$(basename "$src" .c).o"
  $CC "${KCFLAGS[@]}" -c "$src" -o "$obj"
  OBJS+=("$obj")
done
$CC -m64 -ffreestanding -fno-pie -fno-pic -mno-red-zone -c "$OS_DIR/kernel/entry.S" -o "$BUILD/entry.o"
$CC -m64 -ffreestanding -fno-pie -fno-pic -mno-red-zone -c "$OS_DIR/kernel/isr.S" -o "$BUILD/isr.o"
if [ -f "$OS_DIR/kernel/user.S" ]; then
  $CC -m64 -ffreestanding -fno-pie -fno-pic -mno-red-zone -c "$OS_DIR/kernel/user.S" -o "$BUILD/user.o"
  OBJS+=("$BUILD/user.o")
fi
if [ -f "$OS_DIR/kernel/syscall_entry.S" ]; then
  $CC -m64 -ffreestanding -fno-pie -fno-pic -mno-red-zone -c "$OS_DIR/kernel/syscall_entry.S" -o "$BUILD/syscall_entry.o"
  OBJS+=("$BUILD/syscall_entry.o")
fi

# userland demo apps (optional: built by tools/build_user.sh when present)
EXTRA_OBJS=()
if [ -f "$OS_DIR/tools/build_user.sh" ] && [ -f "$OS_DIR/user/hello.S" ]; then
  echo "== [1b/4] userland demos"
  bash "$OS_DIR/tools/build_user.sh"
  "${EMIT_BLOB[@]}" "$BUILD/hello.elf" "$BUILD/user_blob.c"
  $CC "${KCFLAGS[@]}" -c "$BUILD/user_blob.c" -o "$BUILD/user_blob.o"
  EXTRA_OBJS+=("$BUILD/user_blob.o")
  if [ -f "$BUILD/capp_blob.c" ]; then
    $CC "${KCFLAGS[@]}" -c "$BUILD/capp_blob.c" -o "$BUILD/capp_blob.o"
    EXTRA_OBJS+=("$BUILD/capp_blob.o")
  fi
fi

# musl-static ABI probes (optional: built by tools/build_musltest.sh)
for probe in printf write unbuf ret; do
  elf="$BUILD/musl_$probe.elf"
  [ -f "$elf" ] || continue
  "${EMIT_BLOB[@]}" "$elf" "$BUILD/musl_${probe}_blob.c" "musl_$probe" >/dev/null
  $CC "${KCFLAGS[@]}" -c "$BUILD/musl_${probe}_blob.c" -o "$BUILD/musl_${probe}_blob.o"
  EXTRA_OBJS+=("$BUILD/musl_${probe}_blob.o")
done

$LD -T "$OS_DIR/kernel/linker.ld" -o "$BUILD/kernel.elf" \
    "$BUILD/entry.o" "$BUILD/isr.o" "${OBJS[@]}" "${EXTRA_OBJS[@]}"
$OBJCOPY -O binary "$BUILD/kernel.elf" "$BUILD/kernel.bin"

KSIZE=$(stat -c %s "$BUILD/kernel.bin")
KSEC=$(( (KSIZE + 511) / 512 ))
MAX=$((448 * 1024))
if [ "$KSIZE" -gt "$MAX" ]; then
  echo "kernel too large: $KSIZE bytes (max $MAX)"; exit 1
fi
echo "   kernel.bin: $KSIZE bytes ($KSEC sectors)"

cat > "$BUILD/sizes2.inc" <<EOF
.equ KERNEL_LBA, 64
.equ KERNEL_SECTORS, $KSEC
EOF

echo "== [2/4] boot stage 2"
$AS --32 -I"$BUILD" -o "$BUILD/stage2.o" "$OS_DIR/boot/stage2.S"
$LD -m elf_i386 -Ttext=0x8000 -e _start -o "$BUILD/stage2.elf" "$BUILD/stage2.o"
$OBJCOPY -O binary "$BUILD/stage2.elf" "$BUILD/stage2.bin"
S2SIZE=$(stat -c %s "$BUILD/stage2.bin")
S2SEC=$(( (S2SIZE + 511) / 512 ))
if [ "$S2SIZE" -gt 32768 ]; then
  echo "stage2 too large: $S2SIZE bytes"; exit 1
fi
echo "   stage2.bin: $S2SIZE bytes ($S2SEC sectors)"

cat > "$BUILD/sizes1.inc" <<EOF
.equ STAGE2_SECTORS, $S2SEC
EOF

echo "== [3/4] boot stage 1"
$AS --32 -I"$BUILD" -o "$BUILD/stage1.o" "$OS_DIR/boot/stage1.S"
$LD -m elf_i386 -Ttext=0x7C00 -e _start -o "$BUILD/stage1.elf" "$BUILD/stage1.o"
$OBJCOPY -O binary "$BUILD/stage1.elf" "$BUILD/stage1.bin"
S1SIZE=$(stat -c %s "$BUILD/stage1.bin")
if [ "$S1SIZE" -ne 512 ]; then
  echo "stage1 must be exactly 512 bytes, got $S1SIZE"; exit 1
fi
echo "   stage1.bin: $S1SIZE bytes"

echo "== [4/4] disk image"
"${IMAGE_TOOL[@]}" \
  --stage1 "$BUILD/stage1.bin" \
  --stage2 "$BUILD/stage2.bin" \
  --kernel "$BUILD/kernel.bin" \
  "${APP_ARGS[@]}" \
  --out "$BUILD/rudyos.img"

echo
echo "build ok: $BUILD/rudyos.img"
