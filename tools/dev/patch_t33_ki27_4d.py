#!/usr/bin/env python3
"""KI-27 tranche 4d (Task 33 web session): round 3 of the stress-tail fixes.

  210  itertools constructors (count/cycle/repeat): instanceDefineField is
       handed a fresh copyString key (and sometimes a fresh value); the
       field-array growth inside collects it before the store lands ->
       dangling fieldKeys read by the *Next natives.
       Fix: build+push the key and the value around each define (mechanical
       transform of all 6 sites in builtin_stdlib_itertools.c).
  192  test_suite_model_export.c: array-initializer native args with fresh
       strings are unrooted both during the initializer itself (a later
       element's copyString collects an earlier one) and across the native
       call. Fixed sites: expArgsSafe (31b), expArgsGguf (31c), srvArgs
       (step 35), hReqArgs (step 35 stream request).

Idempotent (per-file guards + marker-aware transform). Exit 1 on MISS.
"""
import re
import sys

T = "KI-27 (T33)"

EDITS = []


def E(path, marker, old, new):
    EDITS.append((path, marker, old, new))


FILE_GUARDS = {
    "src/stdlib/builtin_stdlib_itertools.c": "root fresh instance field keys",
    "tests/test_suite_model_export.c": "srvArgs[3] = OBJ_VAL(copyCString(\"127.0.0.1\"))",
}

# ------------------------------------------------------------- suite 192 ---
E("tests/test_suite_model_export.c", f"{T}: safetensors export args rooted",
  """        Value expArgsSafe[2] = { baseModel, OBJ_VAL(copyCString("build/test_sym_exp.safetensors")) };
        Value resSafe = torchExportModelNative(2, expArgsSafe);""",
  f"""        Value expArgsSafe[2] = {{ baseModel, OBJ_VAL(copyCString("build/test_sym_exp.safetensors")) }};
        push(expArgsSafe[1]); /* {T}: root fresh native args */
        Value resSafe = torchExportModelNative(2, expArgsSafe);
        pop();""")

E("tests/test_suite_model_export.c", f"{T}: gguf export args rooted",
  """        Value expArgsGguf[2] = { baseModel, OBJ_VAL(copyCString("build/test_sym_exp.gguf")) };
        Value resGguf = torchExportModelNative(2, expArgsGguf);""",
  f"""        Value expArgsGguf[2] = {{ baseModel, OBJ_VAL(copyCString("build/test_sym_exp.gguf")) }};
        push(expArgsGguf[1]); /* {T}: root fresh native args */
        Value resGguf = torchExportModelNative(2, expArgsGguf);
        pop();""")

E("tests/test_suite_model_export.c", f"{T}: serving create args rooted",
  """        Value srvArgs[5] = { NONE_VAL, NONE_VAL, INT_VAL(8000), OBJ_VAL(copyCString("127.0.0.1")), OBJ_VAL(copyCString("test-model")) };
        Value srvVal = torchServingCreateServerNative(5, srvArgs);""",
  f"""        Value srvArgs[5];
        srvArgs[0] = NONE_VAL;
        srvArgs[1] = NONE_VAL;
        srvArgs[2] = INT_VAL(8000);
        srvArgs[3] = OBJ_VAL(copyCString("127.0.0.1"));
        push(srvArgs[3]); /* {T}: root fresh native args */
        srvArgs[4] = OBJ_VAL(copyCString("test-model"));
        push(srvArgs[4]); /* {T} */
        Value srvVal = torchServingCreateServerNative(5, srvArgs);
        pop();
        pop();""")

E("tests/test_suite_model_export.c", f"{T}: serving request args rooted",
  """        Value hReqArgs[4] = {
            srvVal,
            OBJ_VAL(copyCString("POST")),
            OBJ_VAL(copyCString("/v1/chat/completions")),
            OBJ_VAL(copyCString(reqJson))
        };
        Value respVal = torchServingHandleRequestNative(4, hReqArgs);""",
  f"""        Value hReqArgs[4];
        hReqArgs[0] = srvVal;
        hReqArgs[1] = OBJ_VAL(copyCString("POST"));
        push(hReqArgs[1]); /* {T}: root fresh native args */
        hReqArgs[2] = OBJ_VAL(copyCString("/v1/chat/completions"));
        push(hReqArgs[2]); /* {T} */
        hReqArgs[3] = OBJ_VAL(copyCString(reqJson));
        push(hReqArgs[3]); /* {T} */
        Value respVal = torchServingHandleRequestNative(4, hReqArgs);
        pop();
        pop();
        pop();""")


def transform_itertools(path):
    data = open(path, "rb").read().decode("utf-8")
    if "root fresh instance field keys" in data:
        print(f"ALREADY {path}: itertools transform")
        return True
    crlf = "\r\n" in data
    pat = re.compile(
        r'instanceDefineField\((\w+), copyString\(("[^"]+"), (\d+)\), (.+?)\);')
    n = len(pat.findall(data))
    if n == 0:
        print(f"MISS {path}: no instanceDefineField(copyString) sites")
        return False
    repl = (r'{ ObjString* _fk = copyString(\2, \3); push(OBJ_VAL(_fk)); '
            r'/* KI-27 (T33): root fresh instance field keys */ '
            r'Value _fv = \4; push(_fv); '
            r'instanceDefineField(\1, _fk, _fv); pop(); pop(); }')
    data2 = pat.sub(repl, data)
    open(path, "wb").write(data2.encode("utf-8"))
    print(f"OK{'(crlf)' if crlf else ''} {path}: transformed {n} instanceDefineField sites")
    return True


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
    ok = True
    ok &= transform_itertools("src/stdlib/builtin_stdlib_itertools.c")
    guarded = set()
    for fpath, gmark in FILE_GUARDS.items():
        try:
            data = open(fpath, "rb").read().decode("utf-8")
        except OSError:
            continue
        if gmark in data:
            guarded.add(fpath)
            print(f"GUARD_SKIP {fpath} (tranche marker present)")
    for path, marker, old, new in EDITS:
        if path in guarded:
            continue
        ok &= apply(path, marker, old, new)
    print("ALL_OK" if ok else "HAD_MISS")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
