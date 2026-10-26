#!/usr/bin/env python3
"""T32 Round 2c — fix tableSet key type in OP_RAISE_FROM (ObjString* not Value)."""
import io
import sys

p = r"G:\project\rudy-lang\src\runtime\vm.c"
data = io.open(p, "rb").read()
old = (b'                    push(exVal); /* T32: root instance+cause across key copy + growth */\n'
       b'                    push(cause); /* T32 */\n'
       b'                    tableSet(&AS_INSTANCE(exVal)->fields, OBJ_VAL(copyString("__cause__", 9)), cause);\n'
       b'                    pop(); pop(); /* T32 */')
new = (b'                    push(exVal); /* T32: root instance+cause across key copy + growth */\n'
       b'                    push(cause); /* T32 */\n'
       b'                    ObjString* t32causeKey = copyString("__cause__", 9); /* T32 */\n'
       b'                    push(OBJ_VAL(t32causeKey)); /* T32 */\n'
       b'                    tableSet(&AS_INSTANCE(exVal)->fields, t32causeKey, cause);\n'
       b'                    pop(); pop(); pop(); /* T32 */')
n = data.count(old)
if n == 1:
    io.open(p, "wb").write(data.replace(old, new))
    print("PATCHED vm.c OP_RAISE_FROM key type")
elif b"t32causeKey" in data:
    print("skip (already fixed)")
else:
    print("  !! count=%d" % n)
    sys.exit(1)
print("ROUND2C_OK")
