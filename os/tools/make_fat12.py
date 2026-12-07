#!/usr/bin/env python3
"""Build a 1.44 MB FAT12 floppy image for the RudyOS read-only /fat mount.

Host build glue. RudyLang cannot write raw bytes yet (its file object's write()
only accepts strings, checked 2026-12-07 on the static interpreter), so this image
generator is Python for now; porting it to rudy (a byte-oriented write API) is
tracked in docs/STORAGE.md. The kernel side is C, like the rest of the OS.
"""
import struct, sys

SECTOR = 512
SEC_PER_CLUSTER = 1
RESERVED = 1
NFATS = 2
ROOT_ENTRIES = 224
TOTAL_SECTORS = 2880
FAT_SECTORS = 9
ROOT_SECTORS = (ROOT_ENTRIES * 32 + SECTOR - 1) // SECTOR
DATA_START = RESERVED + NFATS * FAT_SECTORS + ROOT_SECTORS

FILES = {
    "HELLO.TXT": b"Hello from the FAT12 volume on RudyOS!\n",
    "DEMO.RDY": (
        'print("fat-rdy-ok")\n'
        'print(open("/fat/HELLO.TXT").read())\n'
    ).encode(),
}

def build():
    img = bytearray(TOTAL_SECTORS * SECTOR)
    bs = bytearray(SECTOR)
    bs[0:3] = b"\xEB\x3C\x90"
    bs[3:11] = b"RUDYOS  "
    struct.pack_into("<H", bs, 11, SECTOR)
    bs[13] = SEC_PER_CLUSTER
    struct.pack_into("<H", bs, 14, RESERVED)
    bs[16] = NFATS
    struct.pack_into("<H", bs, 17, ROOT_ENTRIES)
    struct.pack_into("<H", bs, 19, TOTAL_SECTORS)
    bs[21] = 0xF0
    struct.pack_into("<H", bs, 22, FAT_SECTORS)
    struct.pack_into("<H", bs, 24, 18)
    struct.pack_into("<H", bs, 26, 2)
    bs[38] = 0x29
    struct.pack_into("<I", bs, 39, 0x12345678)
    bs[43:54] = b"RUDYOS FAT "
    bs[54:62] = b"FAT12   "
    bs[510] = 0x55
    bs[511] = 0xAA
    img[0:SECTOR] = bs

    fat = bytearray(FAT_SECTORS * SECTOR)
    fat[0] = 0xF0
    fat[1] = 0xFF
    fat[2] = 0xFF  # first two entries: 0xFF0, 0xFFF
    next_cluster = 2
    root = bytearray(ROOT_SECTORS * SECTOR)
    entry = 0
    for name, data in FILES.items():
        cluster = next_cluster
        nclusters = (len(data) + SECTOR - 1) // SECTOR
        next_cluster += nclusters
        # allocate a contiguous chain
        for c in range(nclusters):
            cur = cluster + c
            nxt = cur + 1 if c + 1 < nclusters else 0xFFF
            off = cur + cur // 2
            if cur & 1:
                fat[off] = (fat[off] & 0x0F) | ((nxt & 0x0F) << 4)
                fat[off + 1] = (nxt >> 4) & 0xFF
            else:
                fat[off] = nxt & 0xFF
                fat[off + 1] = (fat[off + 1] & 0xF0) | ((nxt >> 8) & 0x0F)
        base = DATA_START * SECTOR + (cluster - 2) * SECTOR
        img[base:base + len(data)] = data
        de = bytearray(32)
        base_name, ext = name.split(".")
        de[0:11] = (base_name.ljust(8)[:8] + ext.ljust(3)[:3]).encode()
        de[11] = 0x20
        struct.pack_into("<H", de, 26, cluster)
        struct.pack_into("<I", de, 28, len(data))
        root[entry * 32:(entry + 1) * 32] = de
        entry += 1
    fat_off = RESERVED * SECTOR
    img[fat_off:fat_off + len(fat)] = fat
    img[fat_off + len(fat):fat_off + 2 * len(fat)] = fat
    root_off = (RESERVED + NFATS * FAT_SECTORS) * SECTOR
    img[root_off:root_off + len(root)] = root
    return bytes(img)

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "fat.img"
    data = build()
    with open(out, "wb") as f:
        f.write(data)
    print("fat12 image: %d bytes -> %s" % (len(data), out))
