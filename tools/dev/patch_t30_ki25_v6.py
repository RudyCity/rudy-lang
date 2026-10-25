#!/usr/bin/env python3
"""Task 30 / KI-25 follow-up v6 (KI-27 class): close the C argument
evaluation-order window in the model-assembly dictSet path.

v5's dictSetRooted roots both arguments, but only once the CALL runs. At
sites where BOTH arguments are freshly built in the call expression -
    dictSetRooted(d, OBJ_VAL(keyStr(a)), OBJ_VAL(keyStr(b)))
- C evaluates keyStr(a) and keyStr(b) BEFORE the callee. keyStr(b) is
copyCString -> copyString -> allocateStringSSO -> tableSet(&vm.strings)
(string interning), and that intern table growth can GC - sweeping the
first key, which nobody has pushed yet. Proven by ASan on the
model-export suite AFTER v5:

    READ  gcWriteBarrierSlow <- gcWriteBarrier <- dictSet <- parseModelMetadata:675
    freed reallocate <- freeObject <- sweep <- collectGarbage
          <- reallocate <- adjustCapacity <- tableSet <- allocateStringSSO
          <- copyString <- copyCString <- parseModelMetadata:675   (the OTHER key)

Fix: for every dictSet site in ai_model_format.c whose value expression
also builds a fresh object, rewrite to a create-push-first macro:

    DICT_SET_SS(dict, keyStr(a), OBJ_VAL(keyStr(b)))
        -> ObjString* _dk = keyStr(a); push(_dk);
           Value _dv = OBJ_VAL(keyStr(b)); push(_dv);   // GC-safe now
           dictSet(dict, _dk, _dv); pop(); pop();

Single-fresh sites stay dictSetRooted (their one fresh argument cannot
GC-sweep anything of ours between creation and the helper's push).
Site dictSetRooted(modelDict, stDict->entries[i].key, .value) passes
pre-existing (rooted-in-source-dict) entries and is reverted to plain
dictSet - its key is a raw Value, not a fresh ObjString*.

This script tokenizes all dictSetRooted( call sites with paren matching,
classifies each, and rewrites the double-fresh sites mechanically.
"""
import sys

REPO = "G:/project/rudy-lang" if sys.platform == "win32" else "/mnt/g/project/rudy-lang"
import os
os.chdir(REPO)

PATH = "src/ai/ai_model_format.c"

MACRO = """
/* KI-27 (Task 30 v6): variant of dictSetRooted for sites whose VALUE is
 * also freshly built inside the call. C evaluates both argument
 * expressions before the callee runs, so dictSetRooted's own pushes come
 * too late: the second keyStr() (string interning inside copyString ->
 * tableSet(&vm.strings) -> adjustCapacity) can GC and sweep the first,
 * not-yet-pushed key (heap-use-after-free in gcWriteBarrierSlow; freed
 * from allocateStringSSO <- copyString <- copyCString - proven at
 * parseModelMetadata after v5). Create and root the key FIRST, then build
 * and root the value, then store. */
#define DICT_SET_SS(dict, kexpr, vval) do { \\
    ObjString* _dk = (kexpr); \\
    push(OBJ_VAL(_dk)); \\
    Value _dv = (vval); \\
    push(_dv); \\
    dictSet((dict), OBJ_VAL(_dk), _dv); \\
    pop(); \\
    pop(); \\
} while (0)
"""

with open(PATH, "r", encoding="utf-8", newline="") as f:
    src = f.read()

assert src.count("dictSetRooted(") == 63, "expected 62 v5 call sites + 1 helper definition"
assert src.count("DICT_SET_SS(") == 0


def split_calls(s, name):
    """Yield (start, end, [dict, arg2, arg3]) for each name( ... ) call."""
    out = []
    i = 0
    while True:
        j = s.find(name + "(", i)
        if j < 0:
            break
        k = j + len(name) + 1
        depth = 1
        while depth:
            c = s[k]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            k += 1
        inner = s[j + len(name) + 1: k - 1]
        # top-level comma split
        args, depth, cur = [], 0, ""
        for ch in inner:
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
            if ch == "," and depth == 0:
                args.append(cur.strip())
                cur = ""
            else:
                cur += ch
        args.append(cur.strip())
        # skip the helper DEFINITION itself: "static void dictSetRooted(...)"
        if s[max(0, j - 12):j] == "static void ":
            i = k
            continue
        out.append((j, k, args))
        i = k
    return out


calls = split_calls(src, "dictSetRooted")
assert len(calls) == 62, f"tokenizer found {len(calls)} calls (expected 62 after skipping the definition)"

FRESH = ("keyStr(", "copyString(", "copyCString(")

rewrites = []  # (start, end, newtext, kind)
for (start, end, args) in calls:
    assert len(args) == 3, f"unexpected arity at {start}: {args}"
    dct, kexpr, vexpr = args
    key_fresh = kexpr.startswith("OBJ_VAL(") and any(f in kexpr for f in FRESH)
    val_fresh = any(f in vexpr for f in FRESH)
    if not key_fresh:
        # the pre-existing-entry copy site: key is a raw Value - revert to plain dictSet
        newtext = f"dictSet({dct}, {kexpr}, {vexpr})"
        rewrites.append((start, end, newtext, "plain"))
    elif val_fresh:
        kinner = kexpr[len("OBJ_VAL("):-1]
        newtext = f"DICT_SET_SS({dct}, {kinner}, {vexpr})"
        rewrites.append((start, end, newtext, "double"))
    else:
        rewrites.append((start, end, None, "keep"))  # single-fresh stays

n_double = sum(1 for r in rewrites if r[3] == "double")
n_plain = sum(1 for r in rewrites if r[3] == "plain")
n_keep = sum(1 for r in rewrites if r[3] == "keep")
print(f"classified: double-fresh={n_double} plain={n_plain} keep(dictSetRooted)={n_keep}")

# apply rewrites back-to-front so indices stay valid
for (start, end, newtext, kind) in sorted(rewrites, key=lambda r: -r[0]):
    if newtext is not None:
        src = src[:start] + newtext + src[end:]

# insert the macro after the dictSetRooted helper definition
anchor = "static void dictSetRooted(ObjDict* dict, Value key, Value value) {\n    push(key);\n    push(value);\n    dictSet(dict, key, value);\n    pop();\n    pop();\n}\n"
assert src.count(anchor) == 1, "dictSetRooted helper anchor drifted"
src = src.replace(anchor, anchor + MACRO, 1)

# final invariants
assert src.count("DICT_SET_SS(") == n_double + 1, "macro call count mismatch (+1 def)"
assert src.count("dictSetRooted(") == n_keep + 1, "dictSetRooted count mismatch (+1 def)"
assert src.count("dictSet(") == n_plain + 2, "raw dictSet( accounting: plain rewrites + dictSetRooted body + DICT_SET_SS macro body"

with open(PATH, "w", encoding="utf-8", newline="") as f:
    f.write(src)
print(f"PATCHED {PATH}: {n_double} sites -> DICT_SET_SS, {n_plain} -> plain dictSet, {n_keep} kept")
print("KI25_V6_DONE")
