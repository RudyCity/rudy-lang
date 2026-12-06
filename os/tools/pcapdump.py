#!/usr/bin/env python3
"""Dump TCP payloads from a QEMU filter-dump pcap file."""
import struct
import sys


def main(path: str) -> int:
    data = open(path, "rb").read()
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic not in (0xA1B2C3D4, 0xD4C3B2A1):
        print("not a pcap", hex(magic))
        return 1
    off = 24
    n = 0
    while off + 16 <= len(data):
        ts, tus, incl, orig = struct.unpack_from("<IIII", data, off)
        off += 16
        frame = data[off:off + incl]
        off += incl
        if len(frame) < 14 + 20:
            continue
        eth_type = struct.unpack_from(">H", frame, 12)[0]
        if eth_type != 0x0800:
            continue
        ip = frame[14:]
        ihl = (ip[0] & 0x0F) * 4
        total = struct.unpack_from(">H", ip, 2)[0]
        if ip[9] != 6:
            continue
        tcp = ip[ihl:]
        sport, dport, seq, ack = struct.unpack_from(">HHII", tcp, 0)
        thl = (tcp[12] >> 4) * 4
        flags = tcp[13]
        payload = tcp[thl:max(thl, total - ihl)]
        if payload:
            print(f"#{n} {sport}->{dport} seq={seq} flags={flags:02x} "
                  f"len={len(payload)} {payload[:24]!r}")
            n += 1
    print("total payload segments:", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
