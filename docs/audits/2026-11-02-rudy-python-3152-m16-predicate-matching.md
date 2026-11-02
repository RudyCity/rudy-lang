# Rudy Lang CPython 3.15.2 — M16 Callable ExceptionGroup Selectors (2026-11-02)

- Workspace `G:\project\rudy-lang`, branch `master`; direct in-place changes only, no AGY/Claude/worktree, no push.
- Added native recursive predicate matching for `ExceptionGroup.subgroup(predicate)` and `ExceptionGroup.split(predicate)`, preserving nested subgroups, identity of direct group matches and class/tuple selectors already available in M15.
- Predicate callables are invoked natively through Rudy's VM and exceptions from callbacks propagate; type/value return is evaluated by native truthiness.
- **348/348** CPython 3.15.2 differential PASS, no fail/skipped/bridged/timeout.
- **90/90** Python compatibility unittests PASS including seven predicate scenarios.
- PEP 654 independent adversarial challenge improved from **3/5** to **4/5 PASS**. Remaining confirmed mismatch: **an `except*` handler raising a new exception currently skips subsequent `except*` clauses**. CPython executes all applicable clauses, then reraises combined errors.
- Evidence: `docs/audits/python-compat-m16-direct-check.json`, `docs/audits/python-compat-m15-pep654-independent-challenge.json`, `tests/python_compat/test_m16_group_predicates.py`.
- More work: per-try handler error accumulator with GC roots and exception-group reraising, additional stress/PEP 654 validation, full 232-suite cross-platform and sanitizers. **Full CPython 3.15.2 remains G0 NO-GO.**
