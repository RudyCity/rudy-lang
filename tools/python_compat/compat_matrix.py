#!/usr/bin/env python3
"""Generate versioned CPython 3.15.2 builtins API signatures and stdlib members inventory.

Queries the official isolated CPython 3.15.2 oracle for exact callable signatures,
parameter counts, exception types, and public stdlib module members.
Never claims semantic parity for unverified members.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/python-compat/python-3152-compatibility-matrix.json"
INV_FILE = ROOT / "docs/python-compat/source-inventory.json"

ORACLE_PROBE_SCRIPT = r"""
import builtins
import importlib
import inspect
import io
import json
import os
import platform
import sys

def probe():
    version = sys.version.split()[0]
    impl = sys.implementation.name

    builtins_list = []
    for name in sorted(dir(builtins)):
        if name.startswith('__'):
            continue
        obj = getattr(builtins, name)
        kind = 'constant'
        sig = None
        doc = (inspect.getdoc(obj) or '').split('\n')[0][:120]
        limitation = None

        if inspect.isclass(obj):
            kind = 'exception' if issubclass(obj, BaseException) else 'type'
        elif callable(obj):
            kind = 'function'

        if callable(obj):
            try:
                sig = str(inspect.signature(obj))
            except Exception as e:
                sig = '(...)'
                limitation = f'No inspectable signature: {type(e).__name__}'

        builtins_list.append({
            'name': name,
            'kind': kind,
            'callable': callable(obj),
            'signature': sig,
            'doc_summary': doc,
            'limitation': limitation,
            'status': 'UNVERIFIED'
        })

    stdlib_names = sorted(sys.stdlib_module_names)
    builtin_mods = set(sys.builtin_module_names)
    stdlib_list = []

    # Modules to extract key signatures for
    CORE_SIG_MODS = {'math', 'json', 'sys', 'os', 'io', 'time', 're', 'itertools', 'functools', 'collections'}

    for mod_name in stdlib_names:
        is_builtin = mod_name in builtin_mods
        can_import = False
        import_err = None
        members = []
        sigs = {}

        # Suppress any stdout/stderr side effects from imported modules (e.g. `this`)
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        try:
            sys.stdout = io.StringIO()
            sys.stderr = io.StringIO()
            m = importlib.import_module(mod_name)
            can_import = True
            all_m = [n for n in dir(m) if not n.startswith('_')]
            members = sorted(all_m)

            if mod_name in CORE_SIG_MODS:
                for fn_name in members[:30]:
                    try:
                        val = getattr(m, fn_name)
                        if callable(val):
                            try:
                                sigs[fn_name] = str(inspect.signature(val))
                            except Exception:
                                sigs[fn_name] = '(...)'
                    except Exception:
                        pass
        except Exception as exc:
            import_err = f'{type(exc).__name__}: {str(exc)[:100]}'
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

        limitation = None
        if not can_import:
            limitation = f'Unavailable in minimal embed distribution: {import_err}'

        stdlib_list.append({
            'name': mod_name,
            'is_builtin': is_builtin,
            'can_import': can_import,
            'import_error': import_err,
            'public_members_count': len(members),
            'public_members': members[:60],  # bounded sample of members
            'signatures': sigs,
            'limitation': limitation,
            'status': 'UNVERIFIED',
            'source_mapping_status': 'NOT_AUDITED'
        })

    return {
        'version': version,
        'implementation': impl,
        'platform': platform.platform(),
        'executable': sys.executable,
        'builtins': builtins_list,
        'stdlib_modules': stdlib_list
    }

print("__JSON_START__")
print(json.dumps(probe(), ensure_ascii=False))
print("__JSON_END__")
"""


def file_hash(path: str) -> str | None:
    f = Path(path)
    if not f.is_file():
        return None
    h = hashlib.sha256()
    with f.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpython", required=True, help="Path to CPython 3.15.2 oracle binary")
    ap.add_argument("--target", default="3.15.2")
    ns = ap.parse_args()

    cpython_exe = Path(ns.cpython).resolve()
    if not cpython_exe.is_file():
        raise SystemExit(f"CPython executable not found: {cpython_exe}")

    result = subprocess.run(
        [str(cpython_exe), "-c", ORACLE_PROBE_SCRIPT],
        text=True,
        encoding="utf-8",
        capture_output=True,
        cwd=ROOT,
        timeout=45,
        shell=False,
    )
    if result.returncode:
        raise SystemExit(f"CPython oracle inventory probe error:\n{result.stderr}")

    raw_out = result.stdout
    if "__JSON_START__" in raw_out and "__JSON_END__" in raw_out:
        json_str = raw_out.split("__JSON_START__")[1].split("__JSON_END__")[0].strip()
    else:
        json_str = raw_out.strip()
    oracle = json.loads(json_str)
    if oracle["version"] != ns.target or oracle["implementation"] != "cpython":
        raise SystemExit(f"Wrong CPython oracle: expected {ns.target} cpython, got {oracle['version']} {oracle['implementation']}")

    # Cross-reference with Rudy's native source inventory
    native_names: set[str] = set()
    stdlib_sources: list[str] = []
    if INV_FILE.is_file():
        try:
            inv = json.loads(INV_FILE.read_text(encoding="utf-8"))
            native_names = set(inv.get("registered_global_builtins", {}).get("names", []))
            stdlib_sources = inv.get("stdlib_source_filenames", [])
        except Exception:
            pass

    # Map Rudy stdlib sources to module names (e.g. builtin_stdlib_math.c -> math)
    source_modules: set[str] = set()
    for s in stdlib_sources:
        base = s.replace("builtin_stdlib_", "").replace("builtin_", "").replace(".c", "")
        source_modules.add(base)

    for b in oracle["builtins"]:
        b["registered_global_in_source"] = b["name"] in native_names
        if b["name"] in native_names:
            b["source_mapping_status"] = "RUDY_SOURCE_NAME_PRESENT"
        else:
            b["source_mapping_status"] = "NOT_IN_RUDY_CORE"

    for m in oracle["stdlib_modules"]:
        if m["name"] in source_modules:
            m["source_mapping_status"] = "RUDY_SOURCE_MODULE_PRESENT"
        else:
            m["source_mapping_status"] = "NOT_AUDITED"

    total_builtins = len(oracle["builtins"])
    functions = sum(1 for b in oracle["builtins"] if b["kind"] == "function")
    types = sum(1 for b in oracle["builtins"] if b["kind"] == "type")
    exceptions = sum(1 for b in oracle["builtins"] if b["kind"] == "exception")
    constants = sum(1 for b in oracle["builtins"] if b["kind"] == "constant")
    matched_names = sum(1 for b in oracle["builtins"] if b["registered_global_in_source"])

    total_stdlib = len(oracle["stdlib_modules"])
    importable_stdlib = sum(1 for m in oracle["stdlib_modules"] if m["can_import"])
    builtin_stdlib = sum(1 for m in oracle["stdlib_modules"] if m["is_builtin"])

    out_data = {
        "schema": "rudy-python-3152-compat-matrix-m0-v2",
        "version": ns.target,
        "oracle_executable": str(cpython_exe),
        "oracle_sha256": file_hash(str(cpython_exe)),
        "oracle_platform": oracle["platform"],
        "warning": "Signatures and members inventoried from CPython 3.15.2 oracle. Name presence is NOT semantic parity.",
        "summary": {
            "builtins_total": total_builtins,
            "builtins_functions": functions,
            "builtins_types": types,
            "builtins_exceptions": exceptions,
            "builtins_constants": constants,
            "builtins_matched_in_rudy_globals": matched_names,
            "stdlib_modules_total": total_stdlib,
            "stdlib_modules_importable": importable_stdlib,
            "stdlib_modules_builtin": builtin_stdlib,
            "stdlib_modules_matched_in_rudy_sources": sum(1 for m in oracle["stdlib_modules"] if m["source_mapping_status"] == "RUDY_SOURCE_MODULE_PRESENT")
        },
        "builtins": oracle["builtins"],
        "stdlib_modules": oracle["stdlib_modules"]
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"TARGET {ns.target} BUILTINS {total_builtins} (func={functions}, type={types}, exc={exceptions}, const={constants})")
    print(f"STDLIB_MODULES {total_stdlib} (importable={importable_stdlib}, builtin={builtin_stdlib})")
    print(f"MATCHED_RUDY_GLOBAL_NAMES {matched_names}")
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()
