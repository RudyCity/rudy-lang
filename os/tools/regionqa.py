#!/usr/bin/env python3
"""Report bright-pixel density in named regions of a screenshot (headless QA)."""
import struct
import sys
import zlib


def read_png(path):
    data = open(path, "rb").read()
    pos = 8
    w = h = None
    idat = bytearray()
    while pos < len(data):
        ln = struct.unpack_from(">I", data, pos)[0]
        tag = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h = struct.unpack(">II", chunk[:8])
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    raw = zlib.decompress(bytes(idat))
    stride = w * 3
    rows, prev, p = [], bytearray(stride), 0
    for _ in range(h):
        ft = raw[p]; p += 1
        cur = bytearray(raw[p:p + stride]); p += stride
        if ft == 1:
            for i in range(3, stride):
                cur[i] = (cur[i] + cur[i - 3]) & 0xFF
        elif ft == 2:
            for i in range(stride):
                cur[i] = (cur[i] + prev[i]) & 0xFF
        elif ft == 3:
            for i in range(stride):
                left = cur[i - 3] if i >= 3 else 0
                cur[i] = (cur[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ft == 4:
            for i in range(stride):
                a = cur[i - 3] if i >= 3 else 0
                b = prev[i]
                c = prev[i - 3] if i >= 3 else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 0xFF
        rows.append(cur); prev = cur
    return w, h, rows


def region(w, rows, x0, y0, x1, y1):
    bright = 0
    total = 0
    for y in range(y0, y1):
        row = rows[y]
        for x in range(x0, x1, 2):
            i = x * 3
            v = (row[i] + row[i + 1] + row[i + 2]) // 3
            if v > 90:
                bright += 1
            total += 1
    return bright, total


def main():
    path = sys.argv[1]
    w, h, rows = read_png(path)
    W, H = w, h
    regions = {
        "top bar": (0, 0, W, 72),
        "logo text": (24, 16, 260, 60),
        "status pill": (W - 440, 20, W - 24, 56),
        "system card": (32, 96, 1050, 306),
        "memory card": (32, 322, 540, 532),
        "network card": (560, 322, 1050, 532),
        "services card": (32, 556, 1050, H - 72),
        "console card": (1080, 96, W - 32, H - 72),
        "bottom bar": (0, H - 48, W, H),
    }
    for name, (x0, y0, x1, y1) in regions.items():
        b, t = region(w, rows, x0, y0, x1, y1)
        print(f"{name:14s} bright={b:6d}/{t:6d}  {100.0*b/max(1,t):5.2f}%")


if __name__ == "__main__":
    main()
