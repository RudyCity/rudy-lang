# Rudy Lang CPython 3.15.2 — M13 Numeric Allocation Identity (2026-11-02)

## Oracle-specific finding

The pinned **CPython 3.15.2** binary from `C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe` caches integer objects **-5 through 1024**, rather than the -5..256 range of CPython 3.12. Verified by repeatedly evaluating `int(str(value))` and checking object IDs. Reuse beyond 1024 is not guaranteed.

The previous adversarial script silently used local Python 3.12 for its oracle, so numeric identity results from that script were not appropriate release evidence for CPython 3.15.2. It now accepts explicit `--cpython` and `--report` flags; new independent evidence is `docs/audits/python-compat-m13-independent-cpython3152.json`.

## Implemented

- Strict Python `int(str)` and `int(float)` retain canonical unboxed cached values within [-5, 1024], while outside that range they preserve separately allocated BigInt-backed integer objects. Legacy `.rdy` integer conversion is unchanged.
- Native `OP_ADD_INT_1`, `OP_SUB_INT_1`, `OP_SUB_INT_2`, and `OP_LESS_INT_2` now dispatch boxed int operands through correct arithmetic comparisons instead of interpreting the object pointer bytes as a floating-point value.
- `range()`, list and tuple indexing, and list/tuple/string slicing accept BigInt-backed integer values where the converted index fits signed 64 bits. This preserves normal use of integers produced by `int('1025')` and larger.

## Verified

- Native Windows Release Rudy build: PASS.
- **306 / 306** native differential tests against pinned CPython 3.15.2, **zero FAIL, skipped, timeout, unsupported or bridged**. Includes **26 new M13 numeric parity cases** with bounds 1024 and 1025. Evidence: `docs/audits/python-compat-m13-direct-check.json`.
- **87 / 87** Python compatibility unittests PASS, including the M13 26-case identity/operations matrix executed directly against pinned CPython 3.15.2.
- Independent CPython 3.15.2 16-case adversarial smoke: **14 PASS / 2 FAIL**; only Unicode escaped surrogate and ExceptionGroup/except* are still failing.

## Limitations and release gate

- Python numeric identities across all constant folding, general arithmetic allocations, and third-party objects are not exhaustively certified; this batch covers conversion paths.
- Generic BigInt conversion beyond signed 64-bit for indices/range and all possible FFI numeric conversions are not certified.
- Large independent test corpus, full native suite, fuzzing, sanitizer/GC stress, Linux and JIT parity still required for production.
- G0 remains **NO-GO** for complete CPython 3.15.2 conformance. Other AI/LFM3 files are not part of this change.
