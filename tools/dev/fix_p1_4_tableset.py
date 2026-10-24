#!/usr/bin/env python3
"""fix_p1_4_tableset.py - one-shot follow-up for patch_p1_4_shapes.py.

DictEntry.key is a Value (dict keys are arbitrary values), so the two
Namespace constructor fallbacks added by P1-4 must AS_STRING() the key
before handing it to tableSet (which takes ObjString*).
"""
import io

P = "src/runtime/vm_call.c"
s = io.open(P, encoding="utf-8", newline="").read()

pairs = [
    ("tableSet(&inst->fields, e->key, e->value);",
     "tableSet(&inst->fields, AS_STRING(e->key), e->value);"),
    ("tableSet(&instance->fields, e->key, e->value);",
     "tableSet(&instance->fields, AS_STRING(e->key), e->value);"),
]
counts = []
for old, new in pairs:
    counts.append(s.count(old))
    s = s.replace(old, new)

io.open(P, "w", encoding="utf-8", newline="").write(s)
print("replaced:", counts)
assert counts == [1, 1], "expected exactly one occurrence of each pattern"
print("fixed vm_call.c")
