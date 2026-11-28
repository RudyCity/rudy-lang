#!/usr/bin/env python3
"""Independent NumPy float16 oracle for experimental Rudy C11 KV conversion."""
import csv
import struct
import subprocess
import sys
import warnings
import numpy as np

def main():
    if len(sys.argv)<2:
        sys.exit("usage: python test_lfm3_fp16_numpy.py /path/to/crosscheck_exe")
    rows=subprocess.check_output(sys.argv[1:],text=True)
    mismatches=[]
    examined=0
    for row in csv.reader(rows.splitlines()):
        bits=int(row[0],16)
        accepted=bool(int(row[1]))
        actual=int(row[2],16)
        f=np.float32(struct.unpack("<f",struct.pack("<I",bits))[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            half=np.float16(f)
        allow=bool(np.isfinite(f) and np.isfinite(half))
        if accepted!=allow:
            mismatches.append((hex(bits),"accepted",accepted,allow))
        elif allow:
            oracle=int(half.view(np.uint16))
            if oracle!=actual:
                mismatches.append((hex(bits),"bits",hex(actual),hex(oracle)))
        else:
            if actual!=0xffff:
                mismatches.append((hex(bits),"invalid-modified",hex(actual)))
        examined+=1
    print(f"NumPy version={np.__version__}; corpus={examined}; differences={len(mismatches)}")
    if mismatches:
        print(mismatches[:10])
        return 1
    if examined!=32768:
        return 2
    print("[PASS] C11 FP16 conversion matches independent NumPy exactly")
    return 0

if __name__=="__main__":
    sys.exit(main())
