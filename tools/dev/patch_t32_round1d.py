#!/usr/bin/env python3
"""T32 Round 1d — final 2 BOOL_VAL lines in builtin_url.c (pair blocks were
already applied by round1b's partial write)."""
import io
import sys

p = r"G:\project\rudy-lang\src\stdlib\builtin_url.c"
data = io.open(p, "rb").read()
old = b"                dictSet(params, OBJ_VAL(copyString(kDec, kDecLen)), BOOL_VAL(true));"
new = b"                dictSetByCString(params, kDec, BOOL_VAL(true)); /* T32 */"
n = data.count(old)
if n == 0 and data.count(new) == 2:
    print("skip    builtin_url.c (already patched)")
elif n == 2:
    io.open(p, "wb").write(data.replace(old, new))
    print("PATCHED builtin_url.c (2 hunks)")
else:
    print("  !! builtin_url.c count=%d" % n)
    sys.exit(1)
print("ROUND1D_OK")
