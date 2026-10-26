#!/usr/bin/env python3
"""repair_t33_dedupe.py — Remove the 5 double-applied KI-27 (T33) insertions
caused by the non-idempotent first re-run of patch_t33_ki27_4b.py.
CRLF-aware; idempotent (safe to re-run).
"""
import sys

T = "KI-27 (T33)"

P = "    push(OBJ_VAL(*outName)); /* KI-27 (T33): root across sibling allocations\n                              * (stem/suffix/parent copyStrings sweep it) */"
G = """
/* KI-27 (T33): exposed so markRoots can keep the registry's registered ids and
 * closures alive; a C-static Table is otherwise invisible to the GC. */
Table* reactGetServerActionRegistry(void) {
    return &serverActionRegistry;
}"""
M = """    /* KI-27 (T33): C-static registries hold GC objects (keys/values); keep them
     * rooted like the http router above. */
    {
        extern Table* reactGetServerActionRegistry(void); /* react_server_actions.c */
        markTable(reactGetServerActionRegistry());
    }"""

REPAIRS = [
    # (path, doubled_text, single_text)
    ("src/core/object_core.c",
     "        pop(); /* KI-27 (T31): setSet */\n        pop(); /* KI-27 (T33): set container */\n        pop(); /* KI-27 (T33): set container */",
     "        pop(); /* KI-27 (T31): setSet */\n        pop(); /* KI-27 (T33): set container */"),
    ("src/stdlib/builtin_stdlib_io.c",
     P + "\n" + P, P),
    ("src/web/react_server_actions.c",
     G + "\n" + G, G),
    ("src/core/memory.c",
     M + "\n" + M, M),
    ("tests/test_suite_5.c",
     "    gcPopTemps(40); /* KI-27 (T33): release the 40 protected keys */\n    gcPopTemps(40); /* KI-27 (T33): release the 40 protected keys */",
     "    gcPopTemps(40); /* KI-27 (T33): release the 40 protected keys */"),
]


def fix(path, doubled, single):
    data = open(path, "rb").read().decode("utf-8")
    crlf = "\r\n" in data
    if crlf:
        doubled = doubled.replace("\n", "\r\n")
        single = single.replace("\n", "\r\n")
    if doubled in data:
        data = data.replace(doubled, single, 1)
        open(path, "wb").write(data.encode("utf-8"))
        print(f"DEDUPED{'(crlf)' if crlf else ''} {path}")
        return True
    if single in data:
        print(f"CLEAN{'(crlf)' if crlf else ''} {path}")
        return True
    print(f"MISS {path}")
    return False


def main():
    ok = True
    for path, doubled, single in REPAIRS:
        ok &= fix(path, doubled, single)
    print("REPAIR_OK" if ok else "REPAIR_MISS")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
