# Rudy Python 3.15.2 M0 framework

The target is CPython 3.15.2. All inventories are **name-only** and do not
imply that Rudy has a compatible implementation. Current strict Python dialect
is not implemented.

Run on Windows:

    python tools/python_compat/bootstrap_oracle.py --download
    python tools/python_compat/inventory.py
    python tools/python_compat/grammar_inventory.py --fetch
    python tools/python_compat/compat_matrix.py --cpython "%TEMP%\rudy-cpython3152-oracle\embedded\python.exe"
    python tools/python_compat/differential_runner.py --cpython "%TEMP%\rudy-cpython3152-oracle\embedded\python.exe" --rudy build/Release/rudy.exe
    python tools/python_compat/report_baseline.py
    python -B -m unittest discover -s tests/python_compat -p test_*.py -v

Run the above Python tools with a locally installed Python 3.12+ interpreter.
Both the CPython portable reference and the v3.15.2 grammar source fetch
are opt-in; the reference archive is verified against the official SHA-256.
They do not install packages or replace the default Python.

The differential runner correctly exits nonzero while differences remain;
the raw case results go to docs/audits/python-compat-m0-baseline.json.
The grammar and standard-library inventory are neither a conformance result
nor a full public API enumeration.

Security: tests run only manually reviewed snippets, not untrusted packages.
Subprocess timeouts and output caps are not a sandbox. Native Rudy tests
do not request an implicit Python bridge.
