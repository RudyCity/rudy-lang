#!/usr/bin/env python3
"""Assemble the RudyOS raw disk image.

Layout:
  LBA 0        boot stage 1 (512 bytes)
  LBA 1..      boot stage 2 (padded to sector)
  LBA 64..     kernel flat binary (padded to sector)
  LBA 2048..   optional app image (a real static Linux binary, e.g. busybox)
"""
import argparse
import os
import sys

KERNEL_LBA = 64
APP_LBA = 2048
SECTOR = 512


def pad(data: bytes, unit: int) -> bytes:
    rem = len(data) % unit
    return data if rem == 0 else data + b"\0" * (unit - rem)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--app", default=None,
                    help="optional app image placed at LBA 2048 (e.g. busybox)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    stage1 = open(args.stage1, "rb").read()
    stage2 = open(args.stage2, "rb").read()
    kernel = open(args.kernel, "rb").read()

    if len(stage1) != SECTOR:
        print(f"stage1 must be {SECTOR} bytes, got {len(stage1)}", file=sys.stderr)
        return 1
    if not stage1.endswith(b"\x55\xaa"):
        print("stage1 is missing the 0x55AA boot signature", file=sys.stderr)
        return 1

    stage2 = pad(stage2, SECTOR)
    kernel = pad(kernel, SECTOR)

    head = stage1 + stage2
    if len(head) > KERNEL_LBA * SECTOR:
        print("stage1 + stage2 exceed the kernel LBA offset", file=sys.stderr)
        return 1
    head = pad(head, KERNEL_LBA * SECTOR)

    image = head + kernel
    width = 0
    if args.app:
        app = pad(open(args.app, "rb").read(), SECTOR)
        if len(app) > (0x10000000 - APP_LBA * SECTOR):
            print("app image too large for the 28-bit LBA window", file=sys.stderr)
            return 1
        image = pad(image, APP_LBA * SECTOR)
        image += app
        width = len(app)
    # keep the image at a multiple of 1 MiB
    image = pad(image, 1024 * 1024)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(image)

    extra = f", app {width} bytes @ LBA {APP_LBA}" if args.app else ""
    print(f"   rudyos.img: {len(image)} bytes, kernel {len(kernel)} bytes "
          f"@ LBA {KERNEL_LBA}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
