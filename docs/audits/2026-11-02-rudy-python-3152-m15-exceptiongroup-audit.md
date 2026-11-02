# Rudy Lang CPython 3.15.2 — M15 ExceptionGroup / except-star Native Implementation Audit (2026-11-02)

## Baseline and scope

- Windows repository: `G:\project\rudy-lang`, branch `master`; no new worktree, no reset, no push.
- Pinned oracle: official CPython 3.15.2 at `C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe`.
- Native runtime: `build/Release/rudy.exe`; native `rudy_test.exe`.
- Unrelated concurrent LFM3/BitNet model changes must remain untouched.

## Implemented and verified in M15

- Native `ExceptionGroup(message, sequence)` constructor accepts nonempty list/tuple of Exception-derived objects. It records immutable `.exceptions` tuple, `.message`, and inherited `.args`.
- Added PEP 654-oriented bytecodes for `except*` partition and propagation: `OP_MATCH_EXCEPTION_STAR`, `OP_RAISE_STAR_REMAINDER`, `OP_BEGIN_EXCEPT_STAR`.
- Typed `except*` handlers split matched/remainder groups, retain hierarchical nested ExceptionGroup subtrees, continue matching remaining child exceptions, and rethrow unmatched remainder.
- Scalar Exception handled with `except*` is wrapped in an ExceptionGroup subclass instance.
- `try/except*/finally` executes `finally` on both fully handled and partially unhandled groups.
- Native methods `.subgroup(exception_class)` and `.split(exception_class|tuple_of_classes)` are registered; results preserve nesting and CPython object-identity conventions for direct/group-child matches.
- Invalid/mixed `except` / `except*` syntax rejected.

## Verification

- Native Windows Release Rudy and rudy_test builds: PASS.
- Main differential vs CPython 3.15.2: **341/341 PASS**, 0 FAIL / TIMEOUT / SKIPPED / UNSUPPORTED / BRIDGED.
- Python compatibility unittest: **89/89 PASS**, with M15 corpus expanded from 15 to 23 parity scenarios.
- Existing legacy Rudy Modern Expressions test: PASS.
- Expanded original independent smoke: **16/16 PASS** vs pinned CPython 3.15.2.
- Focused native suites: Python **6/6**, Exceptions **1/1**, GC-filtered **4/4** PASS.
- Evidence: `docs/audits/python-compat-m15-direct-check.json`, `docs/audits/python-compat-m15-independent-cpython3152.json`.

## Independent PEP 654 challenges (not in release PASS corpus)

Five fresh adversarial probes, not overlapping main manifest, returned **3 PASS / 2 FAIL**. Evidence `docs/audits/python-compat-m15-pep654-independent-challenge.json`.

1. **OPEN P1: Exception raised within one except-star handler must not skip subsequent except-star clauses.** Example: ValueError handler raises RuntimeError, later TypeError handler should still execute; current Rudy misses it. Correct implementation needs a per-try pending-raise accumulator and aggregate reraising after all clauses, preserving original subgroup and new exception context.
2. **OPEN P1: Callable predicates in `ExceptionGroup.subgroup()`/`.split()`**. These methods currently accept exception classes and tuples of exception classes, but not callback predicates, unlike CPython 3.15.2.

Additional unproven semantics: BaseExceptionGroup (including non-Exception children), exception annotations/tracebacks/contexts, `derive()`, deep GC stress, nested handler failures and multi-exception aggregation, async/generator exception-group edge cases, full official CPython library corpus.

## Gate decision

**G0 NO-GO for full CPython 3.15.2 compatibility.** Green 341-case regression and original 16-case independent smoke certify only implemented paths; new adversarial suite explicitly demonstrates outstanding errors.

## Proposed M16 follow-up

- Add per-try `except*` pending-exception list rooted on the VM stack, or equivalent frame-owned state. Use an internal try handler around each typed clause, append newly raised exceptions, continue remaining clauses, and propagate a correctly aggregated group only after every handler runs.
- Add predicate-based recursive splitting: evaluate user callback at each group and leaf, preserve subgroup hierarchy, support `subgroup(predicate)` and `split(predicate)` with nested group semantics and reentrancy-safety.
- Independent 100+ PEP654 fuzz cases, GC stress and native JIT/Windows/Linux validation, then a fresh audit. Do not equate one smoke suite's PASS count with production certification.
