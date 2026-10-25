#!/usr/bin/env python3
"""Task 30 / KI-25 follow-up v5 (KI-27 class): root the model-assembly
dictSet path (ai_model_format.c).

Evidence (identical on the pre-fix control build build/zai/asan29/rudy_test
AND on asan30 - i.e. NOT a Task-30 regression, but a live red suite in the
current tree):

    testModelExportAndInferenceSuite (rc=1)
      ==ERROR: AddressSanitizer: heap-use-after-free
         READ in gcWriteBarrierSlow (memory.c) <- gcWriteBarrier <- dictSet
              <- parseModelMetadata (ai_model_format.c:675)
              <- assembleModelDict <- rmdlLoadModelMmap <- rmdlLoadModel
              <- torchLoadModelNative <- callValue <- run
      freed-by: free <- reallocate <- freeObject <- sweep <- collectGarbage
              <- reallocate <- adjustDictCapacity <- dictSet (same site)

Root cause: the 59 dictSet call sites in this file pass their keys (and
often values) as fresh, unrooted C locals - keyStr/copyCString strings.
dictSet's growth or generational write-barrier path can trigger a GC that
sweeps those not-yet-stored arguments. This is the same systemic class as
the raise-path fixes (v3/v4); here it bites in NORMAL builds too through
plain GC timing, which is why the suite is red on the unmodified control.

Fix: a tiny file-local sink that roots both arguments around the call,
then a mechanical transform of every dictSet( call site in this file to
dictSetRooted(. The push/pop pair brackets dictSet exactly, so every
caller's stack discipline is unchanged; rooting already-rooted values is
harmless.
"""
import sys

REPO = "G:/project/rudy-lang" if sys.platform == "win32" else "/mnt/g/project/rudy-lang"
import os
os.chdir(REPO)

PATH = "src/ai/ai_model_format.c"

HELPER = """#define keyStr copyCString

/* KI-27 (Task 30): dictSet into a rooted dict still receives its key (and
 * often value) as fresh, unrooted C locals - the growth or write-barrier
 * path inside dictSet can trigger a GC that sweeps them before the store
 * lands (proven by the model-export suite: heap-use-after-free in
 * gcWriteBarrierSlow via parseModelMetadata's metadata loop, identical on
 * the pre-fix control build - this class bites in NORMAL builds too).
 * Root both arguments around the call. The push/pop pair brackets dictSet
 * exactly, so every caller's stack discipline is unchanged. */
static void dictSetRooted(ObjDict* dict, Value key, Value value) {
    push(key);
    push(value);
    dictSet(dict, key, value);
    pop();
    pop();
}
"""

with open(PATH, "r", encoding="utf-8", newline="") as f:
    src = f.read()

n_calls = src.count("dictSet(")
assert n_calls == 62, f"expected 62 dictSet( call sites (59 lines, 3 lines are multi-call), found {n_calls}"
assert src.count("#define keyStr copyCString") == 1, "keyStr macro anchor drifted"
assert src.count("dictSetRooted(") == 0, "unexpected pre-existing dictSetRooted"

# 1) transform every call site first (the helper is inserted afterwards,
#    so its internal dictSet( call is not rewritten).
src = src.replace("dictSet(", "dictSetRooted(")
assert src.count("dictSet(") == 0
assert src.count("dictSetRooted(") == 62

# 2) insert the helper right after the keyStr macro.
anchor = "#define keyStr copyCString\n"
assert src.count(anchor) == 1
src = src.replace(anchor, HELPER, 1)

assert src.count("dictSet(") == 1, "helper body should be the only raw dictSet call"

with open(PATH, "w", encoding="utf-8", newline="") as f:
    f.write(src)
print(f"PATCHED {PATH}: 62 call sites -> dictSetRooted, helper inserted")
print("KI25_V5_DONE")
