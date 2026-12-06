#!/usr/bin/env python3
"""Grab a QEMU VGA screenshot through the HMP monitor and convert PPM to PNG.

Usage: python screenshot.py <monitor_port> <out.png> [device]
       python screenshot.py --ppm-to-png <in.ppm> <out.png>
Requires QEMU started with: -monitor telnet:127.0.0.1:<port>,server,nowait
"""
import os
import socket
import struct
import sys
import time
import zlib


def monitor_cmd(port: int, cmd: str, wait: float = 1.5) -> str:
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    s.settimeout(3)
    chunks = []
    try:
        time.sleep(0.2)
        try:
            chunks.append(s.recv(4096))
        except socket.timeout:
            pass
        s.sendall(cmd.encode() + b"\n")
        deadline = time.time() + wait
        while time.time() < deadline:
            try:
                data = s.recv(4096)
            except socket.timeout:
                break
            if not data:
                break
            chunks.append(data)
            if b"(qemu)" in data:
                break
    finally:
        s.close()
    return b"".join(chunks).decode("utf-8", "replace")


def png_write(path: str, width: int, height: int, rgb_rows: list) -> None:
    raw = bytearray()
    for row in rgb_rows:
        raw.append(0)
        raw.extend(row)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", zlib.compress(bytes(raw), 9)))
        f.write(chunk(b"IEND", b""))


def ppm_to_png(ppm_path: str, png_path: str) -> None:
    data = open(ppm_path, "rb").read()
    # P6\n<w> <h>\n<max>\n<binary>
    parts = []
    idx = 0
    while len(parts) < 4:
        while data[idx:idx + 1].isspace():
            idx += 1
        if data[idx:idx + 1] == b"#":
            while data[idx:idx + 1] != b"\n":
                idx += 1
            continue
        start = idx
        while not data[idx:idx + 1].isspace():
            idx += 1
        parts.append(data[start:idx])
    idx += 1
    magic, w, h, maxv = parts[0], int(parts[1]), int(parts[2]), int(parts[3])
    assert magic == b"P6" and maxv == 255, (magic, maxv)
    px = data[idx:]
    stride = w * 3
    rows = [px[i * stride:(i + 1) * stride] for i in range(h)]
    png_write(png_path, w, h, rows)


def main() -> int:
    if len(sys.argv) >= 4 and sys.argv[1] == "--ppm-to-png":
        ppm_to_png(sys.argv[2], sys.argv[3])
        print(f"wrote {sys.argv[3]} ({os.path.getsize(sys.argv[3])} bytes)")
        return 0
    port = int(sys.argv[1])
    out = sys.argv[2]
    device = sys.argv[3] if len(sys.argv) > 3 else None
    ppm = os.path.splitext(out)[0] + ".ppm"
    cmd = f"screendump {ppm}"
    if device:
        cmd += f" {device}"
    print(monitor_cmd(port, cmd))
    for _ in range(20):
        if os.path.exists(ppm) and os.path.getsize(ppm) > 100:
            break
        time.sleep(0.2)
    if not os.path.exists(ppm):
        print(f"no screenshot written: {ppm}", file=sys.stderr)
        return 1
    ppm_to_png(ppm, out)
    print(f"wrote {out} ({os.path.getsize(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
