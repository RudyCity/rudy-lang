import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
p = os.path.join(ROOT, "src", "runtime", "vm_ops_oop.c")
d = open(p, "rb").read()
old = b"Value value;\r\n        bool haveMethod = false;"
alt = b"Value value;\n        bool haveMethod = false;"
new = b"Value value = NONE_VAL;\r\n        bool haveMethod = false;"
new_alt = b"Value value = NONE_VAL;\n        bool haveMethod = false;"
if new in d or new_alt in d:
    print("already fixed")
elif d.count(old) == 1:
    open(p, "wb").write(d.replace(old, new, 1))
    print("fixed (crlf)")
elif d.count(alt) == 1:
    open(p, "wb").write(d.replace(alt, new_alt, 1))
    print("fixed (lf)")
else:
    raise SystemExit("anchor not found or not unique")
