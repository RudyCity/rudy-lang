# Rudy Lang CPython 3.15.2 — M17 Multi-Handler except-star Error Aggregation (2026-11-02)

## Scope

- Direct changes to `G:\project\rudy-lang` branch `master`, no delegation/worktree, no reset, no push.
- The preexisting M13-M16 work and unrelated ongoing LFM3/BitNet changes are preserved.

## Implementation

- `OP_STAR_INIT` allocates a GC-reachable per-try pending-error list, preserving the caught group separately.
- `OP_MATCH_EXCEPTION_STAR` partitions the remaining subgroup without clobbering the pending-error list. New dedicated bytecodes `OP_STAR_DROP_MATCH` and `OP_STAR_ROTATE_MATCH` preserve local variable slots and stack shape for both `except* T:` and `except* T as e:`.
- The compiler places a catch-all internal `OP_TRY` around each except-star handler body; `OP_STAR_APPEND_RAISE` captures newly raised exceptions and continues later matching clauses instead of aborting prematurely.
- At completion, `vmAggregateExceptionStar()` combines unhandled original group remainder and newly raised exceptions; `OP_RAISE_STAR_REMAINDER` raises the result. `OP_STAR_COMBINE` passes the aggregate to existing `finally` mechanics.
- The pending list is owned by the VM operand stack, not global static state; nested exception-group dispatch can retain independent pending accumulators.

## Verification

- Native Windows Release Rudy and `rudy_test` builds **PASS**.
- **357/357** CPython 3.15.2 differential cases PASS, **0 FAIL, unsupported, skipped, timed-out or bridged**.
- **91/91** Python compatibility unittest PASS (M17 nine-case independent matrix of raised handler scenarios).
- Prior independent adversarial PEP 654 suite **5/5 PASS** (was 4/5). `except_star_raise_continues` now matches official CPython.
- Native Python **6/6**, native Exceptions **1/1**, native GC filter **4/4**, native JIT filter **5/5** all PASS. These overlap with registered native suites; not 16 independent certificates.
- Existing Modern Expressions `.rdy` smoke PASS.
- Evidence: `docs/audits/python-compat-m17-direct-check.json`, `docs/audits/python-compat-m15-pep654-independent-challenge.json`, `tests/python_compat/test_m17_exceptstar_raised.py`.

## Residual conformance work

1. **PEP 654 completeness:** `BaseExceptionGroup` and non-Exception subclasses, deriving subclassed groups with `derive()`, metadata/traceback/cause/context preservation, multiple raised BaseException classes, and arbitrary deeply nested handler behavior remain unproven.
2. **Compiler legality:** enforce all CPython `except*` compile-time rules, including illegal `break`, `continue`, `return` from except-star handlers, and mixed `except`/`except*` grammar.
3. **GC/reentrancy safety:** stress nested recursive groups, malicious predicate callbacks, oversized/empty groups, complex exception chains; ASAN/UBSAN, JIT switchovers, Windows/Linux cross-platform.
4. **Full Python coverage:** the 357-case differential manifest and focused native filters are not a CPython test suite. Full 232 native suites, stdlib/package integration, interpreter and parser fuzzing, compatibility/performance release gates remain outstanding.

**Decision:** M17 target certified for covered scenarios, but **G0 NO-GO** for 100% CPython 3.15.2 compatibility. No release certification or production deployment claim.
