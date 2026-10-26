#!/usr/bin/env python3
"""Task 30 / KI-3: mechanical sweep of direct ->chars reads to objStringChars().

After the cons-string representation lands, any raw `x->chars` read on a
possibly-cons string is a NULL dereference. This sweep rewrites receiver
shapes observed in the tree:

    str->chars            -> objStringChars(str)
    args[i]->chars        -> objStringChars(args[i])
    AS_STRING(v)->chars   -> objStringChars(AS_STRING(v))
    entry->key->chars     -> objStringChars(entry->key)
    ((ObjString*)x)->chars-> objStringChars(((ObjString*)x))

Excluded on purpose:
  - assignments `x->chars = ...` (lookahead) — creation sites stay raw
  - src/core/memory.c entirely (runs during GC; flattening allocates)
  - include/rudy headers (zero sites; object.h defines the helpers)

Idempotent: run 2 finds zero remaining `->chars` reads.
Usage: python tools/dev/sweep_t30_chars.py [repo_root]
"""
import os
import re
import sys

EXCLUDED_FILES = (
    "src/core/memory.c",   # GC internals: raw access is required and correct
)
EXCLUDED_DIRS = ()

# receiver: parenthesized expr (1 nesting level, not preceded by ident char)
# | identifier chain with optional call args / index suffixes / arrow parts
RECV = (
    r"(?:"
    r"(?<![A-Za-z_0-9)\]])\((?:[^()\n]|\([^()\n]*\))+\)"
    r"|[A-Za-z_][A-Za-z_0-9]*"
    r"(?:\([^()\n]*\))?"
    r"(?:\[[^\]\[\n]*\])?"
    r"(?:->[A-Za-z_][A-Za-z_0-9]*(?:\([^()\n]*\))?(?:\[[^\]\[\n]*\])?)*"
    r")"
)
PAT = re.compile("(" + RECV + ")->chars(?![ \t]*=[^=])")
ANY = re.compile(r"(->|\.)chars")

SELFTEST_CHECKS = [
    ("str->chars", "objStringChars(str)"),
    ("args[i]->chars", "objStringChars(args[i])"),
    ("AS_STRING(v)->chars", "objStringChars(AS_STRING(v))"),
    ("entry->key->chars[0]", "objStringChars(entry->key)[0]"),
    ("((ObjString*)p)->chars", "objStringChars(((ObjString*)p))"),
    # C precedence: (ObjString*)slots[i]->chars == (ObjString*)((slots[i])->chars)
    ("(ObjString*)slots[i]->chars", "(ObjString*)objStringChars(slots[i])"),
    ("foo(x)->chars", "objStringChars(foo(x))"),
    ("a->chars == NULL", "objStringChars(a) == NULL"),
    ("memcmp(m->chars, n->chars, 3)",
     "memcmp(objStringChars(m), objStringChars(n), 3)"),
]


def selftest():
    ok = True
    for old, want in SELFTEST_CHECKS:
        got = PAT.sub(lambda m: "objStringChars(%s)" % m.group(1), old)
        status = "ok" if got == want else "FAIL"
        if got != want:
            ok = False
        print(f"[{status}] {old!r} -> {got!r}")
    # assignment must be untouched
    assign = "s->chars = t;"
    got = PAT.sub(lambda m: "objStringChars(%s)" % m.group(1), assign)
    status = "ok" if got == assign else "FAIL"
    if got != assign:
        ok = False
    print(f"[{status}] {assign!r} untouched")
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def sweep(root):
    pat_count = 0
    changed_files = 0
    leftovers = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        if rel_dir == ".":
            rel_dir = ""
        if any(rel_dir.startswith(d) for d in EXCLUDED_DIRS):
            continue
        for fn in filenames:
            if not fn.endswith(".c"):
                continue
            path = os.path.join(dirpath, fn)
            rel = (rel_dir + "/" + fn) if rel_dir else fn
            if rel in EXCLUDED_FILES:
                continue
            with open(path, "rb") as f:
                data = f.read()
            text = data.decode("latin-1")
            n = len(PAT.findall(text))
            if n:
                text = PAT.sub(lambda m: "objStringChars(%s)" % m.group(1), text)
                with open(path, "wb") as f:
                    f.write(text.encode("latin-1"))
                changed_files += 1
                pat_count += n
                print(f"[SWEEP] {rel}: {n} site(s)")
            for i, line in enumerate(text.split("\n"), 1):
                if ANY.search(line):
                    leftovers.append(f"{rel}:{i}: {line.strip()[:110]}")
    print(f"SWEEP-TOTAL: {pat_count} rewritten in {changed_files} files")
    print(f"LEFTOVERS: {len(leftovers)} remaining ->chars/.chars lines (review)")
    for l in leftovers:
        print("  " + l)
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(selftest())
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    sys.exit(sweep(root))


if __name__ == "__main__":
    main()
