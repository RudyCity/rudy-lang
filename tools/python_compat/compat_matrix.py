#!/usr/bin/env python3
"""Generate versioned CPython builtins and stdlib name inventory; no parity claims."""
import argparse
import json
from pathlib import Path
import subprocess
ROOT = Path(__file__).resolve().parents[2]
QUERY = ("import builtins,sys,json;"
         "print(json.dumps({'version':sys.version.split()[0],"
         "'implementation':sys.implementation.name,"
         "'builtins':sorted(n for n in dir(builtins) if not n.startswith('__')),"
         "'stdlib_modules':sorted(sys.stdlib_module_names)}))")
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpython", required=True)
    ap.add_argument("--target", default="3.15.2")
    ns = ap.parse_args()
    result = subprocess.run([ns.cpython, "-c", QUERY], text=True,
                            encoding="utf-8", capture_output=True,
                            cwd=ROOT, timeout=15, shell=False)
    if result.returncode:
        raise SystemExit("CPython inventory error: " + result.stderr)
    oracle = json.loads(result.stdout)
    if oracle["version"] != ns.target or oracle["implementation"] != "cpython":
        raise SystemExit("Wrong CPython oracle version")
    inv = json.loads((ROOT / "docs/python-compat/source-inventory.json").read_text())
    native_names = set(inv["registered_global_builtins"]["names"])
    builtins = [{"name": n, "registered_global_in_source": n in native_names,
                 "status": "UNVERIFIED"} for n in oracle["builtins"]]
    modules = [{"name": n, "status": "UNVERIFIED",
                "source_mapping_status": "NOT_AUDITED"} for n in oracle["stdlib_modules"]]
    out = ROOT / "docs/python-compat/python-3152-compatibility-matrix.json"
    out.write_text(json.dumps({"schema": "python-compat-m0-v1", "version": ns.target,
                  "warning": "Name presence is NOT semantic parity",
                  "builtins": builtins, "stdlib_modules": modules}, indent=2)+"\n",
                  encoding="utf-8")
    print("TARGET", ns.target, "BUILTINS", len(builtins),
          "STDLIB_MODULES", len(modules),
          "NATIVE_NAME_MATCHES", sum(x["registered_global_in_source"] for x in builtins))
    print("SAVED", out)
if __name__ == "__main__":
    main()
