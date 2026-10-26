#!/usr/bin/env python3
"""T32 Round 2b — convert ALL rStr dictSet lines in react_engine.c (26 sites,
same both-fresh pattern, identical semantics)."""
import io
import re
import sys

p = r"G:\project\rudy-lang\src\web\react_engine.c"
data = io.open(p, "rb").read()
n = len(re.findall(rb'dictSet\((\w+), OBJ_VAL\(rStr\("([^"]+)"\)\), (.+?)\);', data))
if n == 0:
    print("skip (already converted)")
else:
    data = re.sub(rb'dictSet\((\w+), OBJ_VAL\(rStr\("([^"]+)"\)\), (.+?)\);',
                  rb'dictSetByCString(\1, "\2", \3); /* T32 */', data)
    io.open(p, "wb").write(data)
    print("PATCHED react_engine.c rStr lines=%d" % n)
print("ROUND2B_OK")
