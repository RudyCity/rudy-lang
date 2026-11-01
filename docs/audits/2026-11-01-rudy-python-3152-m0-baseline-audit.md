# M0 Audit — CPython 3.15.2 versus Rudy Native

**Date:** 2026-11-01 (Asia/Jakarta)
**Decision:** M0 PARTIAL / NO-GO, full conformance not yet certified.

- Oracle: 3.15.2 at C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe
- Oracle SHA256: d4e19e9a33268fb0ce575a24ab2d4b85972524f1933df008a6befc14dce19fbd
- Rudy SHA256: 8717da4a6c236bb2cdc23ce8fe6bc8169f63fd04c17661fee14f5b19dfeeee22
- Executed cases: 24; PASS 13; FAIL 11; SKIPPED 0; TIMEOUT 0
- Observed lexical TOKEN declarations: 105
- Observed VM opcode declarations: 153
- Observed core builtin registrations: 53
- CPython builtin names: 149
- CPython PEG grammar rules found in v3.15.2: 278 (all UNVERIFIED)
- CPython stdlib module names: 296

The API inventory is name-only. Every entry is UNVERIFIED until individually compared with CPython. The fixture count is not an overall Python compatibility percentage.

## Direct observed deficits

- Large integers, bool-int numeric and dict-key semantics diverge.
- Unicode indexing, iterator return types and Python-only strict syntax diverge.
- Python 3.15 frozendict/sentinel are missing in Rudy.

## Evidence and execution

- Differential runner: tools/python_compat/differential_runner.py
- Official portable 3.15.2 oracle bootstrapping: tools/python_compat/bootstrap_oracle.py
- Source inventory: tools/python_compat/inventory.py
- Full JSON: docs/audits/python-compat-m0-baseline.json
- Mismatch list: docs/python-compat/semantic-gap-ledger.md

## Open M0 gates

- [ ] Full CPython PEG production inventory and negative syntax tests
- [ ] Full stdlib public API/member map, platform-specific signatures
- [ ] Exception source spans and detailed semantic comparisons
- [ ] Multi-platform/GC/JIT/security conformance matrix
- [ ] Independent reviewer approval and final complete Rudy regression

No interpreter/runtime source was intentionally modified by M0. Native tests did not request the CPython bridge. Fixture subprocess isolation is not a security sandbox.
