# M18 Independent Oracle-Correctness Audit — Rudy Lang Python 3.15.2

Date: 2026-11-02. Workspace `G:\project\rudy-lang`, branch `master`.

## Cause of apparent last remaining failure

The independent smoke script previously defaulted to `sys.executable`, which was local **Python 3.12.7**, despite the project targeting a pinned **CPython 3.15.2** oracle. The `numeric_identity_fresh` sample comparing two `int('999')` values yielded `False True` in Python 3.12.7 but `True True` in the pinned 3.15.2 oracle, due to the different integer cache behavior. Rudy also yielded `True True`, so this was an **oracle-version mismatch**, not an outstanding Rudy 3.15.2 incompatibility for that probe.

## Remediation

- `tools/python_compat/expanded_smoke_20261102.py` now defaults to the canonical 3.15.2 embedded oracle, supports `RUDY_CPYTHON315_ORACLE` and explicit `--cpython`, and **aborts** if the executable is absent or not version 3.15.2. It never silently falls back to a different Python.
- Exact independent output comparison after the fix: **16 PASS / 0 FAIL**, 0 skipped, run under the version gate. Evidence `docs/audits/python-compat-m18-pinned-cpython3152-smoke.json`.
- A separate fresh primary differential from this session reported **357 PASS / 0 FAIL / 0 unsupported / 0 skipped / 0 timeout / 0 bridged** with 91/91 Python compatibility unittests passing. Evidence `docs/audits/python-compat-m17-independent-refresh.json`.
- Source has concurrent uncommitted M17 ExceptionGroup and native LFM3 work: these were not touched, staged, reset or included in this audit-only scope.

## Release decision

**G0 remains NO-GO** for full CPython 3.15.2 compatibility. Green 357-case primary plus 16-case independent smoke are test-scope-specific; wider corpus, complete native test suite 223–232, robust PEP 654 recursive tests, GC stress, sanitizer, JIT, Windows/Linux and realistic package compatibility remain uncertified. This result removes the **false smoke failure**, not all possible semantic gaps.
