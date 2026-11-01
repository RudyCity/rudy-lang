# M0 Python Compatibility Differential Framework

The target is CPython **3.15.2**. Test cases are local, small, reviewed source
fragments; **not** a full Python conformance suite. All tests are executed in
separate CPython and native Rudy subprocesses, with per-case timeout and
bounded stdout/stderr. A PASS compares the observable case result only, not
the entire interpreter semantics.

Use an exact CPython 3.15.2 executable for baseline and certification:

```powershell
python tools/python_compat/differential_runner.py --cpython "$env:TEMP\rudy-cpython3152-oracle\embedded\python.exe" --rudy "build\Release\rudy.exe" --target 3.15.2
```

If CPython 3.15.2 is unavailable, a **provisional only** run is allowed:

```powershell
python tools/python_compat/differential_runner.py --cpython "C:\Users\USER\AppData\Local\Programs\Python\Python314\python.exe" --allow-provisional
```

A provisional run returns nonzero status by design, even if every test passes.
The generated JSON records oracle/rudy SHA256, OS, version, cases and status.
No CPython bridge is requested (`RUDY_NO_BRIDGE=1` enforced); this harness never counts bridged results as
native passes. The current Rudy CLI does not yet expose strict `.py` mode;
strict-dialect tests intentionally expose this gap.

Generate the source-name (not semantic!) inventory:

```powershell
python tools/python_compat/inventory.py
```

Generate the production-level grammar inventory (278 rules, 686 alternatives):

```powershell
python tools/python_compat/grammar_inventory.py --fetch
```

Generate the builtins API signatures and stdlib exports inventory (149 builtins, 296 stdlib modules):

```powershell
python tools/python_compat/compat_matrix.py --cpython "$env:TEMP\rudy-cpython3152-oracle\embedded\python.exe"
```

Generate the P0/P1/P2 discrepancy ledger and audit report:

```powershell
python tools/python_compat/report_baseline.py
```

Run test framework unit tests:

```powershell
python -m unittest discover -s tests/python_compat -p test_*.py -v
```

**Scope & Limits:** The M0 suite contains 120 curated differential test cases (78 PASS, 42 FAIL; G0 NO-GO) across:
- numbers (arbitrary precision, bool-as-int, float div, negatives)
- grammar (comprehensions, walrus, match/case, f-strings, lambdas, statements, expressions, invalid syntax productions)
- builtins (len, range, abs, min, max, all, any, isinstance, divmod, id)
- scopes (global, nonlocal, closure, listcomp scope isolation, UnboundLocalError)
- exceptions (try/except, try/finally, try/else, raise from, custom exceptions)
- datamodel (dunders __len__, __getitem__, __call__, __contains__, __str__, __repr__, __mro__, property)
- iteration (lazy iterators, generator yield/from, iter/next, StopIteration)
- unicode (codepoint indexing, multi-byte length, slicing, unicode identifiers)
- python_315 (frozendict PEP 814, sentinel PEP 661, lazy import PEP 810)
- strict_dialect (rejection of non-Python Rudy extensions: ??, |>, ??=, ?., =>)

Security sandboxing for arbitrary scripts is NOT provided by subprocess isolation alone.
Use only reviewed fixtures in a non-privileged workspace without secrets.
