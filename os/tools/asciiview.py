#!/usr/bin/env python3
"""Render a PNG as coarse ASCII art for headless layout inspection."""
import sys
import zlib
import struct


def read_png(path):
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    w = h = bitdepth = colortype = None
    idat = bytearray()
    while pos < len(data):
        ln = struct.unpack_from(">I", data, pos)[0]
        tag = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h, bitdepth, colortype = struct.unpack(">IIBB", chunk[:10])
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    assert bitdepth == 8 and colortype == 2, (bitdepth, colortype)
    raw = zlib.decompress(bytes(idat))
    stride = w * 3
    rows = []
    prev = bytearray(stride)
    p = 0
    for _ in range(h):
        ft = raw[p]
        p += 1
        cur = bytearray(raw[p:p + stride])
        p += stride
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
                pa = abs(b - c)
                pb = abs(a - c)
                pc = abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 0xFF
        rows.append(cur)
        prev = cur
    return w, h, rows


def main():
    path = sys.argv[1]
    cols = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    w, h, rows = read_png(path)
    rows_per_cell = max(1, h // (cols * 500 // 1000 // 2) if False else h // 36)
    # sample a grid of cols x (cols*h/w/2) cells
    ch = max(1, int(round(cols * h / w / 2.0)))
    ramp = " .:-=+*#%@"
    out = []
    for cy in range(ch):
        line = []
        y0 = cy * h // ch
        y1 = max(y0 + 1, (cy + 1) * h // ch)
        for cx in range(cols):
            x0 = cx * w // cols
            x1 = max(x0 + 1, (cx + 1) * w // cols)
            tot = 0
            n = 0
            for y in range(y0, y1, max(1, (y1 - y0) // 3)):
                row = rows[y]
                for x in range(x0, x1, max(1, (x1 - x0) // 3)):
                    i = x * 3
                    tot += row[i] + row[i + 1] + row[i + 2]
                    n += 1
            v = tot // max(1, n) // 3
            line.append(ramp[min(9, v * 10 // 256)])
        out.append("".join(line))
    print("\n".join(out))
    # color hints
    print("\nsize:", w, "x", h)


if __name__ == "__main__":
    main()
