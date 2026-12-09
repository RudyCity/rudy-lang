#!/bin/bash
# RudyOS build driver. Run inside WSL:
#   wsl -d Ubuntu bash /mnt/g/project/rudy-lang/os/tools/build.sh
set -euo pipefail

OS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$OS_DIR/build"
INCLUDE="$OS_DIR/include"
mkdir -p "$BUILD"

# Reproducible builds: the kernel banner embeds __DATE__/__TIME__, which would
# otherwise make every build unique. GCC honours SOURCE_DATE_EPOCH for those
# macros, so pin it to the current commit time (or 0 for source drops without
# git metadata). Same source + same epoch => bit-identical image.
if [ -z "${SOURCE_DATE_EPOCH:-}" ]; then
  SOURCE_DATE_EPOCH="$(git -C "$(cd "$OS_DIR/.." && pwd)" log -1 --format=%ct 2>/dev/null || true)"
fi
if [ -z "${SOURCE_DATE_EPOCH:-}" ]; then
  echo "build.sh: warning: no SOURCE_DATE_EPOCH and no git metadata; using 0" >&2
  SOURCE_DATE_EPOCH=0
fi
export SOURCE_DATE_EPOCH

CC=${CC:-gcc}
LD=${LD:-ld}
AS=${AS:-as}
OBJCOPY=${OBJCOPY:-objcopy}
# The image assembler and blob emitter are Rudy programs (tools/*.rdy), run by
# the interpreter built from this repository (build-wsl-gcc/rudy) or supplied
# via $RUDY.  Clean checkouts without an interpreter (CI, the Docker builder
# stage) fall back to the POSIX shell bootstrap tools (tools/*.sh), which emit
# exactly the same bytes.  No Python is involved on either path.
RUDY=${RUDY:-$(cd "$OS_DIR/.." && pwd)/build-wsl-gcc/rudy}
# An interpreter from another distro can exist but fail to start (glibc
# mismatch); probe it instead of trusting the file bit.
if [ -x "$RUDY" ] && "$RUDY" --version >/dev/null 2>&1; then
  EMIT_BLOB=("$RUDY" "$OS_DIR/tools/emit_blob.rdy")
  IMAGE_TOOL=("$RUDY" "$OS_DIR/tools/image.rdy")
else
  EMIT_BLOB=(sh "$OS_DIR/tools/emit_blob.sh")
  IMAGE_TOOL=(sh "$OS_DIR/tools/image.sh")
  echo "build.sh: note: no usable Rudy interpreter at $RUDY; using the POSIX bootstrap tools" >&2
fi

KCFLAGS=(-m64 -ffreestanding -fno-pie -fno-pic -mno-red-zone -mcmodel=small
         -fno-stack-protector -fno-builtin -fno-asynchronous-unwind-tables
         -O2 -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare
         -I"$INCLUDE" -I"$BUILD")
if [ "${H34_BOOT:-0}" = "1" ]; then
  KCFLAGS+=(-DH34_BOOT)
fi
if [ "${H34_STUB:-0}" = "1" ]; then
  KCFLAGS+=(-DH34_STUB)
fi
if [ "${H34_FAST:-0}" = "1" ]; then
  KCFLAGS+=(-DH34_FAST)
fi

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

H34_VMLINUZ="$OS_DIR/build/alpine/vmlinuz-lts"
H34_INITRAMFS="$OS_DIR/build/alpine/initramfs-lts"
H34_VMLINUZ_LBA=40960
H34_INITRAMFS_LBA=65536
if [ -f "$H34_VMLINUZ" ] && [ -f "$H34_INITRAMFS" ]; then
  VMLINUZ_BYTES=$(stat -c %s "$H34_VMLINUZ")
  INITRAMFS_BYTES=$(stat -c %s "$H34_INITRAMFS")
  cat > "$BUILD/h34_image.h" <<EOF
#define H34_VMLINUZ_LBA $H34_VMLINUZ_LBA
#define H34_VMLINUZ_SECTORS $(( (VMLINUZ_BYTES + 511) / 512 ))
#define H34_INITRAMFS_LBA $H34_INITRAMFS_LBA
#define H34_INITRAMFS_SECTORS $(( (INITRAMFS_BYTES + 511) / 512 ))
EOF
  echo "   h34: vmlinuz $VMLINUZ_BYTES B -> LBA $H34_VMLINUZ_LBA, initramfs $INITRAMFS_BYTES B -> LBA $H34_INITRAMFS_LBA"
else
  cat > "$BUILD/h34_image.h" <<'EOF'
#define H34_VMLINUZ_LBA 0
#define H34_VMLINUZ_SECTORS 0
#define H34_INITRAMFS_LBA 0
#define H34_INITRAMFS_SECTORS 0
EOF
  echo "   h34: no alpine assets"
fi

echo "== [0b/4] ext2 root volume"
FS_ARGS=()
PAD_ARGS=()
APP2_ARGS=()
FAT_ARGS=()
FAT_LBA=18432
PAD_BYTES=0
FS_LBA=4096
FS_SIZE=1048576
if command -v mke2fs >/dev/null 2>&1; then
  ROOTDIR="$BUILD/ext2root"
  rm -rf "$ROOTDIR"
  mkdir -p "$ROOTDIR/docs"
  printf 'Hello from the ext2 volume on RudyOS!\n' > "$ROOTDIR/hello.txt"
  printf 'RudyOS ext2 rootfs - docs/readme.txt\n' > "$ROOTDIR/docs/readme.txt"
  printf 'original ext2 write target\n' > "$ROOTDIR/write.txt"
  cat > "$ROOTDIR/demo.rdy" <<'RDY'
print("ext2-rdy-ok")
print(open("/ext2/hello.txt").read())
RDY
  E2FSPROGS_FAKE_TIME="$SOURCE_DATE_EPOCH" mke2fs -q -F -t ext2 -b 1024 -I 128 \
    -O ^has_journal,^resize_inode,^dir_index \
    -U 00000000-0000-0000-0000-000000000000 -L RUDYOS \
    -d "$ROOTDIR" "$BUILD/ext2.img" 1024
  FS_BYTES=$(stat -c %s "$BUILD/ext2.img")
  FS_ARGS=(--ext2 "$BUILD/ext2.img" --ext2-lba "$FS_LBA")
  FS_END_LBA=$(( FS_LBA + (FS_BYTES + 511) / 512 ))
  # Writable Rudy File Store (RFS): 1 MiB appended after the ext2 volume, with
  # the last sector reserved for the boot-counter persistence proof.
  RFS_LBA=$FS_END_LBA
  RFS_SECTORS=2048
  FS_SCRATCH_LBA=$(( RFS_LBA + RFS_SECTORS - 1 ))
  PAD_BYTES=$(( (RFS_LBA + RFS_SECTORS) * 512 ))
  cat > "$BUILD/fs_image.h" <<EOF
#define FS_IMAGE_LBA $FS_LBA
#define FS_IMAGE_SECTORS $(( (FS_BYTES + 511) / 512 ))
#define FS_RFS_LBA $RFS_LBA
#define FS_RFS_SECTORS $RFS_SECTORS
#define FS_SCRATCH_LBA $FS_SCRATCH_LBA
#define FS_SCRATCH_SECTORS 1
EOF
  echo "   ext2.img: $FS_BYTES bytes -> LBA $FS_LBA"
else
  cat > "$BUILD/fs_image.h" <<EOF
#define FS_IMAGE_LBA 0
#define FS_IMAGE_SECTORS 0
#define FS_RFS_LBA 0
#define FS_RFS_SECTORS 0
#define FS_SCRATCH_LBA 0
#define FS_SCRATCH_SECTORS 0
EOF
  echo "   mke2fs not found; ext2 volume disabled"
fi
# Read-only FAT12 volume (built by tools/make_fat12.py; see that file for why
# the generator is Python for now).
if command -v python3 >/dev/null 2>&1; then
  python3 "$OS_DIR/tools/make_fat12.py" "$BUILD/fat.img" >/dev/null
  FAT_BYTES=$(stat -c %s "$BUILD/fat.img")
  FAT_SECTORS=$(( (FAT_BYTES + 511) / 512 ))
  FAT_ARGS=(--fat "$BUILD/fat.img" --fat-lba "$FAT_LBA")
  cat > "$BUILD/fat_image.h" <<EOF
#define FS_FAT_LBA $FAT_LBA
#define FS_FAT_SECTORS $FAT_SECTORS
EOF
  if [ $(( (FAT_LBA + FAT_SECTORS) * 512 )) -gt "$PAD_BYTES" ]; then
    PAD_BYTES=$(( (FAT_LBA + FAT_SECTORS) * 512 ))
  fi
  echo "   fat.img: $FAT_BYTES bytes -> LBA $FAT_LBA"
else
  cat > "$BUILD/fat_image.h" <<EOF
#define FS_FAT_LBA 0
#define FS_FAT_SECTORS 0
EOF
  echo "   python3 not found; FAT volume disabled"
fi

# Second app slot: the static Rudy interpreter (built by
# os/tools/build_rdy_static.sh) at LBA 8192, loaded from disk like busybox.
if [ -f "$BUILD/rdy_static/rudy_static" ]; then
  APP2_BYTES=$(stat -c %s "$BUILD/rdy_static/rudy_static")
  APP2_LBA=8192
  APP2_SECTORS=$(( (APP2_BYTES + 511) / 512 ))
  APP2_ARGS=(--app2 "$BUILD/rdy_static/rudy_static" --app2-lba "$APP2_LBA")
  cat > "$BUILD/app2_image.h" <<EOF
#define APP2_IMAGE_LBA $APP2_LBA
#define APP2_IMAGE_SECTORS $APP2_SECTORS
EOF
  if [ $(( (APP2_LBA + APP2_SECTORS) * 512 )) -gt "$PAD_BYTES" ]; then
    PAD_BYTES=$(( (APP2_LBA + APP2_SECTORS) * 512 ))
  fi
  echo "   rudy_static: $APP2_BYTES bytes -> LBA $APP2_LBA"
else
  cat > "$BUILD/app2_image.h" <<EOF
#define APP2_IMAGE_LBA 0
#define APP2_IMAGE_SECTORS 0
EOF
  echo "   no os/build/rdy_static/rudy_static; static Rudy slot disabled"
fi
if [ "$PAD_BYTES" -gt 0 ]; then
  PAD_ARGS=(--pad-bytes "$PAD_BYTES")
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
if [ -f "$OS_DIR/kernel/sched.S" ]; then
  $CC -m64 -ffreestanding -fno-pie -fno-pic -mno-red-zone -c "$OS_DIR/kernel/sched.S" -o "$BUILD/task_switch.o"
  OBJS+=("$BUILD/task_switch.o")
fi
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
  if [ -f "$BUILD/socktest_blob.c" ]; then
    $CC "${KCFLAGS[@]}" -c "$BUILD/socktest_blob.c" -o "$BUILD/socktest_blob.o"
    EXTRA_OBJS+=("$BUILD/socktest_blob.o")
  fi
  if [ -f "$BUILD/futex_blob.c" ]; then
    $CC "${KCFLAGS[@]}" -c "$BUILD/futex_blob.c" -o "$BUILD/futex_blob.o"
    EXTRA_OBJS+=("$BUILD/futex_blob.o")
  fi
  if [ -f "$BUILD/unixsock_blob.c" ]; then
    $CC "${KCFLAGS[@]}" -c "$BUILD/unixsock_blob.c" -o "$BUILD/unixsock_blob.o"
    EXTRA_OBJS+=("$BUILD/unixsock_blob.o")
  fi
  if [ -f "$BUILD/shmfutex_blob.c" ]; then
    $CC "${KCFLAGS[@]}" -c "$BUILD/shmfutex_blob.c" -o "$BUILD/shmfutex_blob.o"
    EXTRA_OBJS+=("$BUILD/shmfutex_blob.o")
  fi
  if [ -f "$BUILD/polltest_blob.c" ]; then
    $CC "${KCFLAGS[@]}" -c "$BUILD/polltest_blob.c" -o "$BUILD/polltest_blob.o"
    EXTRA_OBJS+=("$BUILD/polltest_blob.o")
  fi
  if [ -f "$BUILD/eventfdt_blob.c" ]; then
    $CC "${KCFLAGS[@]}" -c "$BUILD/eventfdt_blob.c" -o "$BUILD/eventfdt_blob.o"
    EXTRA_OBJS+=("$BUILD/eventfdt_blob.o")
  fi
  if [ -f "$BUILD/sysinfot_blob.c" ]; then
    $CC "${KCFLAGS[@]}" -c "$BUILD/sysinfot_blob.c" -o "$BUILD/sysinfot_blob.o"
    EXTRA_OBJS+=("$BUILD/sysinfot_blob.o")
  fi
  if [ -f "$BUILD/timerfdt_blob.c" ]; then
    $CC "${KCFLAGS[@]}" -c "$BUILD/timerfdt_blob.c" -o "$BUILD/timerfdt_blob.o"
    EXTRA_OBJS+=("$BUILD/timerfdt_blob.o")
  fi
  if [ -f "$BUILD/signalfdt_blob.c" ]; then
    $CC "${KCFLAGS[@]}" -c "$BUILD/signalfdt_blob.c" -o "$BUILD/signalfdt_blob.o"
    EXTRA_OBJS+=("$BUILD/signalfdt_blob.o")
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
  "${FS_ARGS[@]}" \
  "${APP2_ARGS[@]}" \
  "${FAT_ARGS[@]}" \
  "${PAD_ARGS[@]}" \
  --out "$BUILD/rudyos.img"

if [ -f "$H34_VMLINUZ" ] && [ -f "$H34_INITRAMFS" ]; then
  dd if="$H34_VMLINUZ" of="$BUILD/rudyos.img" bs=512 seek="$H34_VMLINUZ_LBA" conv=notrunc status=none
  dd if="$H34_INITRAMFS" of="$BUILD/rudyos.img" bs=512 seek="$H34_INITRAMFS_LBA" conv=notrunc status=none
  echo "   h34: assets appended to the image"
fi

# Build manifest: lets anyone verify the bits they booted. The container image
# publishes the same file as /rudyos.checksums.txt.
BUSYBOX_EMBEDDED=no
if [ -f "$BUILD/busybox" ]; then BUSYBOX_EMBEDDED=yes; fi
{
  echo "# RudyOS build manifest"
  echo "source_date_epoch: $SOURCE_DATE_EPOCH"
  echo "busybox_app: $BUSYBOX_EMBEDDED"
  for f in stage1.bin stage2.bin kernel.bin ext2.img rudyos.img; do
    [ -f "$BUILD/$f" ] || continue
    echo "$(sha256sum "$BUILD/$f" | cut -d' ' -f1)  $f"
  done
} > "$BUILD/checksums.txt"
echo "== checksums"
cat "$BUILD/checksums.txt"

echo
echo "build ok: $BUILD/rudyos.img"
