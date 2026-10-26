#!/usr/bin/env python3
"""KI-27 tranche 4g (Task 33 web session): react_reconciler.c both-fresh
dictSet windows.

rStr is a plain alias of copyCString (no rooting). Every
`dictSet(x, OBJ_VAL(rStr(K)), OBJ_VAL(rStr(V)))` in react_reconciler.c is a
C argument-evaluation window: the key is allocated first, then the value's
allocation can collect the unrooted key before dictSet's own growth bracket
runs, storing a dangling key (suite 200 onion: convergence -> test_request).

Mechanically rewrites all 15 sites to key-first form:
  { ObjString* _k = rStr(K); push(OBJ_VAL(_k)); dictSet(x, OBJ_VAL(_k), OBJ_VAL(rStr(V))); pop(); }

Idempotent. Exit 1 if sites remain unconverted.
"""
import re
import sys

T = "KI-27 (T33)"
PATH = "src/web/react_reconciler.c"
GUARD = "key-first (arg-eval window)"


def main():
    data = open(PATH, "rb").read().decode("utf-8")
    crlf = "\r\n" in data
    nl = "\r\n" if crlf else "\n"
    if GUARD in data:
        print(f"ALREADY {PATH}")
        print("ALL_OK")
        return
    pat = re.compile(r'dictSet\((\w+), OBJ_VAL\(rStr\((.+?)\)\), OBJ_VAL\(rStr\((.+?)\)\)\);')
    sites = pat.findall(data)
    if not sites:
        print(f"MISS {PATH}: no both-fresh dictSet(rStr, rStr) sites found")
        sys.exit(1)
    indent_of = {}
    for m in re.finditer(r'^([ \t]*)dictSet\(\w+, OBJ_VAL\(rStr\(.+?\)\), OBJ_VAL\(rStr\(.+?\)\)\);[ \t]*$', data, re.M):
        indent_of[m.group(0)] = m.group(1)

    def repl(m):
        recv, key, val = m.group(1), m.group(2), m.group(3)
        whole = m.group(0)
        ind = indent_of.get(whole, "")
        return (f"{ind}{{ ObjString* _k = rStr({key}); push(OBJ_VAL(_k)); "
                f"/* {T}: key-first (arg-eval window) */ "
                f"dictSet({recv}, OBJ_VAL(_k), OBJ_VAL(rStr({val}))); pop(); }}")

    data2 = pat.sub(repl, data)
    open(PATH, "wb").write(data2.encode("utf-8"))
    print(f"OK{'(crlf)' if crlf else ''} {PATH}: converted {len(sites)} both-fresh dictSet sites")
    leftover = pat.findall(data2)
    if leftover:
        print(f"WARNING: {len(leftover)} sites remain")
        sys.exit(1)
    print("ALL_OK")
    sys.exit(0)


if __name__ == "__main__":
    main()
