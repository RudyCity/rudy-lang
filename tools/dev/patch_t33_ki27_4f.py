#!/usr/bin/env python3
"""KI-27 tranche 4f (Task 33 web session): suite 200 convergence loop.

  200  reactRunSelfHealingCycleNative holds the first-pass heal result dict
       (plus the values extracted from it) in unrooted C locals across the
       rStr() key allocations and the second reactSelfHealNative call.
       Under stress-GC the dict is swept and (when its memory is recycled
       through the freelist) the reads silently return garbage - no ASan
       signal, the convergence report just ends with final_score < 100 and
       the suite assertion fails. Rooting the four locals fixes it.

Idempotent (file guard). Exit 1 on MISS.
"""
import sys

T = "KI-27 (T33)"
PATH = "src/tooling/audit_auto_heal.c"
GUARD = "root across the rStr windows"

EDITS = [
    (f"{T}: cycle roots first-pass result",
     """    Value firstPassArgs[2] = { currentRoutes, components };
    Value firstPassRes = reactSelfHealNative(2, firstPassArgs);
    if (!IS_DICT(firstPassRes)) return NONE_VAL;""",
     f"""    Value firstPassArgs[2] = {{ currentRoutes, components }};
    Value firstPassRes = reactSelfHealNative(2, firstPassArgs);
    if (!IS_DICT(firstPassRes)) return NONE_VAL;
    gcProtectTemp(firstPassRes); /* {T}: root across the rStr windows and
                                   * the second heal pass below */"""),

    (f"{T}: cycle roots extracted values",
     """    Value patchesVal = NONE_VAL;
    dictGet(AS_DICT(firstPassRes), OBJ_VAL(rStr("patches")), &patchesVal);""",
     f"""    Value patchesVal = NONE_VAL;
    dictGet(AS_DICT(firstPassRes), OBJ_VAL(rStr("patches")), &patchesVal);
    gcProtectTemp(healedRoutesVal); /* {T} */
    gcProtectTemp(patchesVal); /* {T} */"""),

    (f"{T}: cycle roots second-pass result",
     """    Value secondPassArgs[2] = { healedRoutesVal, components };
    Value secondPassRes = reactSelfHealNative(2, secondPassArgs);
    int remainingIssues = 0;""",
     f"""    Value secondPassArgs[2] = {{ healedRoutesVal, components }};
    Value secondPassRes = reactSelfHealNative(2, secondPassArgs);
    gcProtectTemp(secondPassRes); /* {T} */
    int remainingIssues = 0;"""),

    (f"{T}: cycle releases the temps",
     """    pop(); // convergenceReport
    return OBJ_VAL(convergenceReport);
}""",
     f"""    pop(); // convergenceReport
    gcPopTemps(4); /* {T}: firstPassRes, healedRoutesVal, patchesVal, secondPassRes */
    return OBJ_VAL(convergenceReport);
}}"""),
]


def apply(path, already, old, new):
    data = open(path, "rb").read().decode("utf-8")
    if already in data:
        print(f"ALREADY {path}: {already}")
        return True
    crlf = "\r\n" in data
    if crlf:
        old = old.replace("\n", "\r\n")
        new = new.replace("\n", "\r\n")
    if old in data:
        data = data.replace(old, new, 1)
        open(path, "wb").write(data.encode("utf-8"))
        print(f"OK{'(crlf)' if crlf else ''} {path}: {already}")
        return True
    print(f"MISS {path}: {already}")
    return False


def main():
    data = open(PATH, "rb").read().decode("utf-8")
    if GUARD in data:
        print(f"GUARD_SKIP {PATH} (tranche marker present)")
        print("ALL_OK")
        return
    ok = True
    for marker, old, new in EDITS:
        ok &= apply(PATH, marker, old, new)
    print("ALL_OK" if ok else "HAD_MISS")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
