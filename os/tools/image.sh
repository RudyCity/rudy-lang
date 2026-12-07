#!/bin/sh
# Assemble the RudyOS raw disk image.
#
# The canonical implementation is os/tools/image.rdy, executed by the Rudy
# interpreter built from this repository.  This POSIX shell version is a
# bootstrap fallback for clean checkouts (CI, the Docker builder stage) where
# no interpreter has been compiled yet.  Both implementations produce a
# byte-identical image.
#
# Layout:
#   LBA 0        boot stage 1 (512 bytes)
#   LBA 1..      boot stage 2 (padded to sector)
#   LBA 64..     kernel flat binary (padded to sector)
#   LBA 2048..   optional app image (a real static Linux binary, e.g. busybox)
set -eu

SECTOR=512
KERNEL_LBA=64
APP_LBA=2048
MIB=1048576

die() {
    echo "image.sh: error: $*" >&2
    exit 1
}

# pad_len <size> <unit> -> padded size
pad_len() {
    rem=$(( $1 % $2 ))
    if [ "$rem" -eq 0 ]; then echo "$1"; else echo $(( $1 + $2 - rem )); fi
}

stage1=
stage2=
kernel=
app=
ext2=
ext2_lba=4096
app2=
app2_lba=8192
fat=
fat_lba=18432
pad_bytes=0
out=
while [ $# -gt 0 ]; do
    case "$1" in
        --stage1) stage1=$2; shift 2 ;;
        --stage2) stage2=$2; shift 2 ;;
        --kernel) kernel=$2; shift 2 ;;
        --app) app=$2; shift 2 ;;
        --ext2) ext2=$2; shift 2 ;;
        --ext2-lba) ext2_lba=$2; shift 2 ;;
        --app2) app2=$2; shift 2 ;;
        --app2-lba) app2_lba=$2; shift 2 ;;
        --fat) fat=$2; shift 2 ;;
        --fat-lba) fat_lba=$2; shift 2 ;;
        --pad-bytes) pad_bytes=$2; shift 2 ;;
        --out) out=$2; shift 2 ;;
        *) die "unknown argument: $1" ;;
    esac
done

[ -n "$stage1" ] && [ -n "$stage2" ] && [ -n "$kernel" ] && [ -n "$out" ] \
    || die "usage: image.sh --stage1 S --stage2 S --kernel K [--app A] --out IMG"
for f in "$stage1" "$stage2" "$kernel"; do
    [ -f "$f" ] || die "missing input file: $f"
done
[ -z "$app" ] || [ -f "$app" ] || die "missing app image: $app"
[ -z "$ext2" ] || [ -f "$ext2" ] || die "missing ext2 image: $ext2"
[ -z "$app2" ] || [ -f "$app2" ] || die "missing app2 image: $app2"
[ -z "$fat" ] || [ -f "$fat" ] || die "missing fat image: $fat"

s1_size=$(stat -c %s "$stage1")
[ "$s1_size" -eq "$SECTOR" ] || die "stage1 must be $SECTOR bytes, got $s1_size"
sig=$(od -An -v -tx1 -j 510 -N 2 "$stage1" | tr -d ' \n')
[ "$sig" = "55aa" ] || die "stage1 is missing the 0x55AA boot signature"

s2_size=$(pad_len "$(stat -c %s "$stage2")" "$SECTOR")
k_size=$(pad_len "$(stat -c %s "$kernel")" "$SECTOR")

head_size=$(( SECTOR + s2_size ))
[ "$head_size" -le $(( KERNEL_LBA * SECTOR )) ] \
    || die "stage1 + stage2 exceed the kernel LBA offset"

total=$(( KERNEL_LBA * SECTOR + k_size ))
width=0
if [ -n "$app" ]; then
    a_size=$(pad_len "$(stat -c %s "$app")" "$SECTOR")
    [ "$a_size" -le $(( 0x10000000 - APP_LBA * SECTOR )) ] \
        || die "app image too large for the 28-bit LBA window"
    total=$(( APP_LBA * SECTOR + a_size ))
    width=$a_size
fi
if [ -n "$ext2" ]; then
    [ "$ext2_lba" -gt 0 ] || die "--ext2-lba must be positive"
    e_off=$(( ext2_lba * SECTOR ))
    e_size=$(stat -c %s "$ext2")
    [ "$total" -le "$e_off" ] || die "ext2 volume overlaps the app image"
    total=$(( e_off + e_size ))
fi
if [ -n "$app2" ]; then
    a2_off=$(( app2_lba * SECTOR ))
    a2_size=$(stat -c %s "$app2")
    [ "$total" -le "$a2_off" ] || die "app2 volume overlaps earlier data"
    total=$(( a2_off + a2_size ))
fi
if [ -n "$fat" ]; then
    f_off=$(( fat_lba * SECTOR ))
    f_size=$(stat -c %s "$fat")
    [ "$total" -le "$f_off" ] || die "fat volume overlaps earlier data"
    total=$(( f_off + f_size ))
fi
# reserve any requested trailing space (scratch sectors after the ext2 volume)
if [ "$pad_bytes" -gt 0 ] && [ "$total" -lt "$pad_bytes" ]; then
    total=$pad_bytes
fi
# keep the image at a multiple of 1 MiB
total=$(pad_len "$total" "$MIB")

parent=$(dirname "$out")
[ "$parent" = "." ] || mkdir -p "$parent"

# A fresh file of the final size; sparse holes read back as zeroes.
: > "$out"
truncate -s "$total" "$out"

dd if="$stage1" of="$out" bs=512 seek=0 conv=notrunc status=none
dd if="$stage2" of="$out" bs=512 seek=1 conv=notrunc status=none
dd if="$kernel" of="$out" bs=512 seek="$KERNEL_LBA" conv=notrunc status=none
if [ -n "$app" ]; then
    dd if="$app" of="$out" bs=512 seek="$APP_LBA" conv=notrunc status=none
fi
if [ -n "$ext2" ]; then
    dd if="$ext2" of="$out" bs=512 seek="$ext2_lba" conv=notrunc status=none
fi
if [ -n "$app2" ]; then
    dd if="$app2" of="$out" bs=512 seek="$app2_lba" conv=notrunc status=none
fi
if [ -n "$fat" ]; then
    dd if="$fat" of="$out" bs=512 seek="$fat_lba" conv=notrunc status=none
fi

extra=
[ -z "$app" ] || extra=", app $width bytes @ LBA $APP_LBA"
echo "   rudyos.img: $total bytes, kernel $k_size bytes @ LBA $KERNEL_LBA$extra"
