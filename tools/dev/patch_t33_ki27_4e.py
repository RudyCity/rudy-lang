#!/usr/bin/env python3
"""KI-27 tranche 4e (Task 33 web session): systematic rooting pass over
tests/test_suite_model_export.c.

The suite creates fresh strings in C locals across native calls that
allocate; under DEBUG_STRESS_GC each such window dangles (evidence moved
:796 -> :900 -> :944 as sites were fixed one by one). This pass finishes
the file mechanically:

  (a) every `Value X = OBJ_VAL(copy...);` NOT already followed by push(X)
      gets `push(X);` inserted right after the declaration;
  (b) every multi-line `Value X[N] = { ... };` initializer containing at
      least one fresh OBJ_VAL(copy...) element is rebuilt element-wise
      with a push after each fresh element.

Pushes intentionally do not pop: the suite runner performs initVM()/freeVM()
around each suite, so leftover stack slots are reclaimed per suite and only
cost retention (they keep the fresh strings alive for the rest of the test,
which is exactly what we want).

Idempotent. Exit 1 if nothing matched but unrooted sites remain.
"""
import re
import sys

T = "KI-27 (T33)"
PATH = "tests/test_suite_model_export.c"


def split_elements(body):
    """Split a multi-line initializer body into top-level elements."""
    elems, depth, cur = [], 0, ""
    for ch in body:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            elems.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        elems.append(cur.strip())
    return elems


def main():
    data = open(PATH, "rb").read().decode("utf-8")
    crlf = "\r\n" in data
    nl = "\r\n" if crlf else "\n"
    orig = data

    # (a) unrooted single declarations
    pat_a = re.compile(
        r'^([ \t]*)Value (\w+) = (OBJ_VAL\(copy(?:CString|String)\([^;]*\)\));[ \t]*\n(?!\1push\(\2\))',
        re.M)
    data, n_a = pat_a.subn(
        r'\1Value \2 = \3;' + nl + r'\1push(\2); /* ' + T + r': root fresh test value */' + nl,
        data)

    # (b) multi-line array initializers with at least one fresh element
    pat_b = re.compile(
        r'^([ \t]*)Value (\w+)\[(\d+)\] = \{' + nl + r'((?:(?!' + nl + r'\1\};).*' + nl + r')*?)\1\};[ \t]*$',
        re.M)
    n_b = 0

    def rebuild(m):
        nonlocal n_b
        indent, name, size, body = m.group(1), m.group(2), m.group(3), m.group(4)
        elems = split_elements(body)
        if not any("OBJ_VAL(copy" in e for e in elems):
            return m.group(0)  # nothing fresh; leave as is
        if len(elems) != int(size):
            return m.group(0)  # unexpected shape; leave as is
        out = [f"{indent}Value {name}[{size}];"]
        for i, e in enumerate(elems):
            out.append(f"{indent}{name}[{i}] = {e};")
            if "OBJ_VAL(copy" in e:
                out.append(f"{indent}push({name}[{i}]); /* {T}: root fresh native args */")
        n_b += 1
        return nl.join(out)

    data = pat_b.sub(rebuild, data)

    if data == orig:
        print("NOTHING_TO_DO (already systematic-rooted?)")
    else:
        open(PATH, "wb").write(data.encode("utf-8"))
        print(f"OK{'(crlf)' if crlf else ''} {PATH}: {n_a} single decls + {n_b} array inits rooted")
    # sanity: no obvious unrooted single decls remain
    leftover = pat_a.findall(data)
    if leftover:
        print(f"WARNING: {len(leftover)} unrooted single decls remain")
        sys.exit(1)
    print("ALL_OK")
    sys.exit(0)


if __name__ == "__main__":
    main()
