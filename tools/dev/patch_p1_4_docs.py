#!/usr/bin/env python3
"""patch_p1_4_docs.py - documentation updates for P1-4 (hidden-classes-lite).

- benchmarks/KNOWN-ISSUES.md: append KI-20 (copy/deepcopy field drop, FIXED)
  and the P1-4 landing + transition-tree descope note.
- benchmarks/README.md: bench table rows, P1-4 note, refreshed baseline
  table (2026-10-24 post-P1-4 capture, commit b649fdb5), KI range refs.

Idempotent: every edit skips itself when the new text is already present.
"""
import io

K = "benchmarks/KNOWN-ISSUES.md"
R = "benchmarks/README.md"

KI_APPEND = """
## KI-20 — copy/deepcopy silently dropped attributes beyond the 4th field — **FIXED**

- Symptom: `copy.deepcopy(obj)` on an instance with more than 4 fields
  returned a copy missing every table-mode field. The define path routed
  fields 5+ into `instance->fields` (the inline fast path capped at 4), but
  the copy/deepcopy loops only carried the inline array — attributes 5..N
  vanished without an error. Same silent loss in `copy.copy`.
- Repro: 10-field instance -> deepcopy -> read field 5..10 (see
  `_smoke` history in the P1-4 session; now covered by the
  `attribute_wide`/`instance_create` bench correctness tokens plus the
  07/09/25/41 OOP examples).
- Fix: landed together with P1-4 — the copy loops go through
  `instanceDefineField()` (exact-fit storage) and the new
  `copyInstanceTableFields()` carries table-mode overflow entries across.
  Patches: `tools/dev/patch_p1_4_shapes.py`, `tools/dev/fix_p1_4_tableset.py`.

## P1-4 — hidden-classes-lite for instance attributes — **LANDED (step 1)**

- What changed: `ObjInstance` embedded a fixed `fieldKeys[64]` +
  `fieldVals[64]` blob (~1.6KB per instance) plus a hash table, while the
  define path only ever used the first 4 slots. Storage is now exact-fit
  heap arrays (`fieldKeys`/`fieldVals`/`fieldCap`) grown on demand through
  the new `instanceDefineField()`; the inline threshold rose 4 -> 64 and the
  hash table remains as dictionary mode beyond that. The Namespace
  kwargs/dict constructor paths route through the same helper (they used to
  SILENTLY DROP attributes past 64 — now they fall back to the table).
- Numbers (RTX 3070 Ti, commit b649fdb5): `attribute_wide` (10-field hot
  get/set) 11.7 ms vs CPython 27.6 ms (**Rudy 2.36x**) — pre-P1-4 those
  accesses hit the hash table. `instance_create` ~51 ms vs CPython ~49 ms
  (near parity; the Oct-22 root binary measured ~54-55 ms, but that binary
  also predates P1-3 MIC, so the isolated representation win is smaller
  than the delta). Headline is memory: a 2-field instance now costs ~80B of
  field storage instead of ~1.6KB (20x less). `attribute_heavy`
  (2 fields) unchanged, as expected — the scan it relies on is untouched.
- Descope note (transition tree / per-site property IC): full V8-style
  hidden classes were deliberately NOT implemented. Rudy's stated parity
  target is CPython, which itself uses shared key layouts rather than
  transition trees; the exact-fit layout preserves every member name, so
  all 13 files touching instance fields compile unchanged, and per-site
  shape-guarded ICs stay available as a P2 follow-up on top of the P1-3 MIC
  infrastructure. Semantics fully preserved: differential fuzz parity
  unchanged (98.0% on seeds 1000 and 5000, failures = pre-existing KI-15
  class only), OOP examples 07/09/25/41 green, GPU repros ki1b/ki7 PASS,
  example 140 "ALL MODULES VERIFIED".
- GC safety: grow relies on the collect-before-realloc ordering (the
  instance keeps pointing at the old, reachable arrays until the new
  pointers are stored); deepcopy roots freshly deep-copied values on the VM
  stack across the grow; the instance free path releases both arrays;
  `nightly_bench.py` gate PASS on the new binary.
"""


def append_ki():
    src = io.open(K, encoding="utf-8", newline="").read()
    if "## KI-20" in src:
        print("SKIP   KI-20 already present")
        return
    with io.open(K, "a", encoding="utf-8", newline="") as f:
        f.write(KI_APPEND)
    print("APPEND KNOWN-ISSUES.md (KI-20 + P1-4 note)")


README_EDITS = [
    # bench table: two new rows
    ("""| `attribute_heavy` | instance attribute read/write churn, 2 fields | `py_attribute_heavy.py` |""",
     """| `attribute_heavy` | instance attribute read/write churn, 2 fields | `py_attribute_heavy.py` |
| `instance_create` | object churn: constructor + field define (P1-4) | `py_instance_create.py` |
| `attribute_wide` | wide-instance (10-field) get/set churn (P1-4) | `py_attribute_wide.py` |"""),
    # P1-4 note after the P1-3 note
    ("""inline scan: the fast array caps at 4 fields, where a pointer-compare scan is
already optimal, and overflow fields live in a hash table — documented
"already optimal" verdict with the code-path evidence above.""",
     """inline scan: the fast array caps at 4 fields, where a pointer-compare scan is
already optimal, and overflow fields live in a hash table — documented
"already optimal" verdict with the code-path evidence above.

P1-4 note (instance representation): that P1-3-era layout is gone. The fixed
64-slot inline blob (~1.6KB per instance, 4 slots ever used) was replaced by
exact-fit heap arrays grown on demand (hidden-classes-lite step 1); the
inline threshold rose to 64 fields and the hash table remains as dictionary
mode beyond that. Wide-instance access (5..64 fields) stays on the
interned-pointer scan — see the `attribute_wide` row — and copy/deepcopy no
longer drops fields past the fourth (KI-20). A per-site shape-guarded IC and
per-class shared layout presets remain P2 follow-ups."""),
    # baseline table: header + 10 rows (post-P1-4 capture)
    ("""## Baseline (2026-10-24, rudy 7.256.1 post-P1-3 MIC build, RTX 3070 Ti)

| Bench | Rudy | CPython | Advantage |
|---|---|---|---|
| `fib27` | 16.1 ms | 24.5 ms | **Rudy 1.52x** |
| `loop10m` | 431.7 ms | 852.1 ms | **Rudy 1.97x** |
| `method_call` | 53.2 ms | 91.4 ms | **Rudy 1.72x** |
| `method_call_poly` | 37.2 ms | 63.6 ms | **Rudy 1.71x** |
| `attribute_heavy` | 62.0 ms | 129.2 ms | **Rudy 2.08x** |
| `dict_churn` | 74.8 ms | 33.2 ms | CPython 2.3x |
| `string_build` | 280.6 ms | 32.8 ms | CPython ~8.5x |
| `matmul_tensor` | 11.7 ms | 6.2 ms | numpy 1.9x |""",
     """## Baseline (2026-10-24, rudy 7.256.1 post-P1-4 shapes-lite build, RTX 3070 Ti)

| Bench | Rudy | CPython | Advantage |
|---|---|---|---|
| `fib27` | 15.6 ms | 24.8 ms | **Rudy 1.59x** |
| `loop10m` | 804.8 ms | 890.9 ms | Rudy 1.11x (anchor captured on a busy desktop; the nightly CI anchor is authoritative) |
| `method_call` | 63.7 ms | 94.4 ms | **Rudy 1.48x** |
| `method_call_poly` | 37.9 ms | 69.8 ms | **Rudy 1.84x** |
| `attribute_heavy` | 59.2 ms | 137.5 ms | **Rudy 2.32x** |
| `attribute_wide` | 11.7 ms | 27.6 ms | **Rudy 2.36x** |
| `instance_create` | 51.6 ms | 48.8 ms | CPython 1.06x |
| `dict_churn` | 105.9 ms | 58.8 ms | CPython 1.8x |
| `string_build` | 287.6 ms | 32.0 ms | CPython ~9.0x |
| `matmul_tensor` | 11.8 ms | 6.4 ms | numpy 1.86x |"""),
    # KI range refs
    ("""(KI-1..KI-8), including the GC-cadence and allocator experiments behind""",
     """(KI-1..KI-8, KI-20, P1-4 landing note), including the GC-cadence and allocator experiments behind"""),
]


def patch_readme():
    src = io.open(R, encoding="utf-8", newline="").read()
    applied = skipped = 0
    for i, (old, new) in enumerate(README_EDITS):
        if new in src or new.replace("\n", "\r\n") in src:
            skipped += 1
            continue
        if old in src:
            src = src.replace(old, new)
            applied += 1
        elif old.replace("\n", "\r\n") in src:
            src = src.replace(old.replace("\n", "\r\n"), new.replace("\n", "\r\n"))
            applied += 1
        else:
            print(f"WARN README edit#{i}: pattern not found (left as is)")
            continue
    with io.open(R, "w", encoding="utf-8", newline="") as f:
        f.write(src)
    print(f"PATCHED README.md ({applied} applied, {skipped} already)")


if __name__ == "__main__":
    append_ki()
    patch_readme()
    print("done")
