# M0 Python compatibility differential framework

The target is CPython **3.15.2**. Test cases are local, small, reviewed source
fragments; **not** a full Python conformance suite. All tests are executed in
separate CPython and native Rudy subprocesses, with per-case timeout and
bounded stdout/stderr. A PASS compares the observable case result only, not
the entire interpreter semantics.

Use an exact CPython 3.15.2 executable for certification:

```powershell
python tools/python_compat/differential_runner.py --cpython "C:\Path\To\Python315\python.exe" --rudy "build\Release\rudy.exe" --target 3.15.2
```

If CPython 3.15.2 is unavailable, a **provisional only** run is allowed:

```powershell
python tools/python_compat/differential_runner.py --cpython "C:\Users\USER\AppData\Local\Programs\Python\Python314\python.exe" --allow-provisional
```

A provisional run returns nonzero status by design, even if every test passes.
The generated JSON records oracle/rudy SHA256, OS, version, cases and status.
No CPython bridge is requested; this harness never counts bridged results as
native passes. The current Rudy CLI does not yet expose strict .py mode;
strict-dialect tests intentionally expose this gap.

Generate the source-name (not semantic!) inventory:

```powershell
python tools/python_compat/inventory.py
```

**Limits:** This first M0 runner does not yet safely execute unknown/untrusted
Python packages, inventory the full 3.15 grammar or standard library public
APIs, compare every exception message/source span, or certify Unicode and
memory semantics. Security sandboxing for arbitrary scripts is NOT provided by
subprocess isolation alone. Use only reviewed fixtures in a non-privileged
workspace without secrets.
