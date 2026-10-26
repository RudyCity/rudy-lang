#!/usr/bin/env python3
"""T32 Round 2d — react_server_actions idObj window + e2e_runner eStr lines."""
import io
import re
import sys

fails = []

# --------------------------------- react_server_actions.c (suite 199) -------
p = r"G:\project\rudy-lang\src\web\react_server_actions.c"
data = io.open(p, "rb").read()
crlf = b"\r\n" in data

def enc(s):
    b = s.encode()
    return b.replace(b"\n", b"\r\n") if crlf else b

hunks = [
    ("    push(OBJ_VAL(idObj));\n    tableSet(&serverActionRegistry, idObj, fnVal);\n    pop(); // idObj",
     "    push(OBJ_VAL(idObj)); /* T32: keep rooted until stored in actionDesc */\n    tableSet(&serverActionRegistry, idObj, fnVal);", 1),
    ('    dictSet(actionDesc, OBJ_VAL(copyString("action_id", 9)), OBJ_VAL(idObj));\n    dictSetByCString(actionDesc, "name", OBJ_VAL(copyString(actionName, (int)strlen(actionName))));\n    dictSet(actionDesc, OBJ_VAL(copyString("execute", 7)), fnVal);\n    pop(); // actionDesc',
     '    dictSetByCString(actionDesc, "action_id", OBJ_VAL(idObj)); /* T32 */\n    dictSetByCString(actionDesc, "name", OBJ_VAL(copyString(actionName, (int)strlen(actionName)))); /* T32 */\n    dictSetByCString(actionDesc, "execute", fnVal); /* T32 */\n    pop(); pop(); /* T32: actionDesc, idObj */', 1),
]
for old, new, expect in hunks:
    n = data.count(enc(old))
    if n == 0 and enc(new) in data:
        continue
    if n != expect:
        fails.append("react_server_actions: count=%d for %r..." % (n, old[:50]))
        continue
    data = data.replace(enc(old), enc(new))
io.open(p, "wb").write(data)
print("PATCHED react_server_actions.c" if not fails else "PARTIAL react_server_actions.c")

# ----------------------------------------- e2e_runner.c eStr lines (202) ----
p = r"G:\project\rudy-lang\src\tooling\e2e_runner.c"
data = io.open(p, "rb").read()
n = len(re.findall(rb'dictSet\((\w+), OBJ_VAL\(eStr\("([^"]+)"\)\), (.+?)\);', data))
if n:
    data = re.sub(rb'dictSet\((\w+), OBJ_VAL\(eStr\("([^"]+)"\)\), (.+?)\);',
                  rb'dictSetByCString(\1, "\2", \3); /* T32 */', data)
    io.open(p, "wb").write(data)
print("PATCHED e2e_runner.c eStr lines=%d" % n)

print("---")
if fails:
    for f in fails:
        print("  !!", f)
    sys.exit(1)
print("ROUND2D_OK")
