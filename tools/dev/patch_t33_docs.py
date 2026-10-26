#!/usr/bin/env python3
"""patch_t33_docs.py - Task 33 (KI-27 tranche 4b-4g, web session) docs.

Updates:
  - benchmarks/KNOWN-ISSUES.md: KI-27 heading -> closed; Task 33 block
    inserted between the Task 32 block and "## KI-26".
  - CHANGELOG.md: new [Unreleased]/Fixed bullet (top of the section).
  - GRAND_PLAN.md: Task 33 update bullet after the Task 32 one.

Markdown idempotency: each edit checks for its full new text first.
"""
import sys

KI = "benchmarks/KNOWN-ISSUES.md"
CL = "CHANGELOG.md"
GP = "GRAND_PLAN.md"

TASK33_BLOCK = """### Task 33 (2026-10-26): the hard tail closed - stress battery 219/221 (flaky pair + phantom only)

A second remote session (web agent over the MCP tunnel, concurrent with the
Superagent's tranche 4) picked up the 12-suite hard core with fresh per-suite
ASan evidence on the tranche-4 build (`build/zai/t33_r_<suite>.log`) and
closed it in six evidence-driven rounds (`tools/dev/patch_t33_ki27_4{b..g}.py`):

- **Central hole: the T31 container brackets rooted key/value but not the
  container itself.** A dict/list/set being built in a C local was swept by
  its own growth collection - UAF at `adjustDictCapacity:446`, or, when the
  freed object was recycled through the freelist, a silently orphaned
  320-byte entries array (the leak signature suites 162/174/182 carried).
  `dictSet`, `setSet` and `listAppend` now root the container across the
  growth path.
- Suite 23: `vmExecuteUnpackEx` roots the popped unpacked value across the
  `newList()`/`listAppend()` windows (the SEGV read a freelist-recycled list).
- Suite 85: `parsePathComponents` roots `*outName` (allocated first, never
  pushed - the only unrooted one of the four components).
- Suite 24: the sqlite SELECT/DELETE loops root each row value across
  `valueToStringAlloc`; the INSERT branch roots rowDict + tNameStr and
  builds each key first (C argument-evaluation window); the DELETE branch
  roots tNameStr across its whole WHERE loop (it was stored dangling into
  db->tables and crashed the next markTable walk).
- Suite 128: the tombstone test's raw C-side `Table` is invisible to the GC -
  its 40 fresh keys were swept by the next copyString and the resize walked
  freed keys. The test now keeps its keys alive for the table's lifetime.
- Suites 162/174/182: `appAddRouteWithMiddlewares` roots the fresh
  `_static_routes` dict across key interning (plus the central container fix).
- Suite 199: `reactDispatchActionNative` roots the `callRudyFunction` result
  across the response construction; the C-static `serverActionRegistry` is
  now traced from `markRoots` via a getter (pattern:
  `getHttpServerRouter`) so registered ids/closures cannot dangle.
- Suites 192/203: `modelDispatchGenerate` caches the default tokenizer in
  the (rooted) model dict - rooting it across the generate window and a
  perf win; the speculative runner roots its fresh prompt string; the
  export/assembly/serving test call sites root their fresh native args
  (evidence walked :796 -> :900 -> :944 -> test_request).
- Suite 210: `builtinNext` roots the generator across `run()` (OP_YIELD's
  `GROW_ARRAY` freed frameSlots mid-realloc); `builtinList` roots the
  iterator between `builtinNext` calls; the itertools constructors root
  fresh `instanceDefineField` keys and values (6 mechanical sites).
- Suite 200: `reactRunSelfHealingCycleNative` held its first/second-pass
  results in unrooted C locals across `rStr` windows - under stress the
  freelist recycled the dict silently (no ASan signal) and the convergence
  report ended with final_health_score < 100. Rooted; the onion then
  surfaced test_request's own window, fixed by:
- **react_reconciler.c carried 16 both-fresh `dictSet(rStr, rStr)` sites** -
  the one react file T32's rStr/eStr conversion missed (`rStr` is a plain
  `copyCString` alias). All converted key-first.

Measured (final tree, `build/zai/t33f_f_<suite>.log` / `t33n_<suite>.log`):

- Stress-GC battery: **219/221 pass** - the fail list is the flaky-LSan 26
  plus the phantom 221; every real suite is green (was 206/221 after
  tranche 4, 202/220 after Task 32).
- Normal battery **220/221** (phantom only); differential fuzz n=100
  seed=1000 100/100 parity; no new LSan sources.
- Bookkeeping: `loop10m --no-jit` measures 480-545 ms again (the T24
  per-op fprintf debug is gone from the tree; JIT 115-131 ms) - the no-JIT
  benchmark is meaningful again. CI runs still do not start jobs (account
  billing).

"""

CHANGELOG_BULLET = """- **KI-27's stress hard tail is closed - the battery is 219/221 with every real suite green (Task 33)**: the T31 container brackets rooted key/value but not the container itself, so a dict/list/set being built in a C local could be swept by its own growth collection (`dictSet`/`setSet`/`listAppend` now root the container too); the 12-suite hard core fell in six evidence-driven rounds - the unpack SEGV (root the popped value across the star-list build), pathlib's unrooted `*outName`, the sqlite SELECT/DELETE/INSERT windows (row values, table names, key-first INSERT keys), the tombstone test's GC-invisible raw `Table`, the web `_static_routes` dict, the react server-action result plus a markRoots-traced `serverActionRegistry`, the default-tokenizer dict (now cached in the rooted model dict), generator/iterator rooting in `builtinNext`/`builtinList` and the itertools constructors, the self-heal convergence cycle's silently-recycled first-pass result (the health-score assertion), and react_reconciler's 16 missed both-fresh `rStr` dictSet sites. Normal 220/220 (phantom aside), fuzz 100/100 parity, no-JIT `loop10m` back at the 480-545 ms baseline.
"""

GP_BULLET = """  - **Update (2026-10-26, Task 33): KI-27's stress tail is closed - 219/221, every real suite green (flaky-LSan 26 + phantom 221 remain).** The second remote session found the central hole the T31 brackets left (containers were not rooted across their own growth) and closed the 12-suite hard core evidence-first in six rounds (`tools/dev/patch_t33_ki27_4{b..g}.py`); normal stays 220/220 and fuzz 100/100 parity. KI-27 as a class is done; what remains in the stress battery is the pre-existing flaky-LSan pair (26/77), tracked separately.
"""

EDITS = [
    # (path, anchor_old, new_text, guard)
    (KI,
     "## KI-27: Runtime construction windows hold unrooted C temporaries (systemic; tranches 1-3 landed - long tail remains)",
     "## KI-27: Runtime construction windows hold unrooted C temporaries (CLOSED 2026-10-26 - Task 33: stress tail green; tranches 1-4 landed)",
     "KI-27: Runtime construction windows hold unrooted C temporaries (CLOSED 2026-10-26"),
    (KI,
     "## KI-26: testDoctorDiagnostics",
     TASK33_BLOCK + "## KI-26: testDoctorDiagnostics",
     "### Task 33 (2026-10-26): the hard tail closed"),
    (CL,
     "### Fixed\n\n",
     "### Fixed\n\n" + CHANGELOG_BULLET,
     "KI-27's stress hard tail is closed - the battery is 219/221"),
    (GP,
     "### 6.2 P3-2",
     GP_BULLET + "\n### 6.2 P3-2",
     "Update (2026-10-26, Task 33): KI-27's stress tail is closed"),
]


def main():
    ok = True
    for path, old, new, guard in EDITS:
        data = open(path, "rb").read().decode("utf-8")
        if guard in data:
            print(f"ALREADY {path}: {guard[:60]}")
            continue
        if old in data:
            data = data.replace(old, new, 1)
            open(path, "wb").write(data.encode("utf-8"))
            print(f"OK {path}: {guard[:60]}")
        else:
            print(f"MISS {path}: anchor not found ({old[:60]!r})")
            ok = False
    print("ALL_OK" if ok else "HAD_MISS")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
