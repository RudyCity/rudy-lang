#!/usr/bin/env python3
"""Generate versioned CPython 3.15.2 builtins API signatures and stdlib members inventory.

Queries the official isolated CPython 3.15.2 oracle for exact callable signatures,
parameter counts, exception types, and public stdlib module members.
Reports unknown, non-introspectable, and platform-specific items with full transparency.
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
import warnings

def probe():
    version = sys.version.split()[0]
    impl = sys.implementation.name

    # 1. Builtins Inventory
    builtins_list = []
    builtins_insp_cnt = 0
    builtins_non_insp_cnt = 0

    for name in sorted(dir(builtins)):
        if name.startswith('__'):
            continue
        obj = getattr(builtins, name)
        kind = 'constant'
        sig = None
        sig_status = 'not_callable'
        doc = (inspect.getdoc(obj) or '').split('\n')[0][:120]
        limitation = None

        if inspect.isclass(obj):
            kind = 'exception' if issubclass(obj, BaseException) else 'type'
        elif callable(obj):
            kind = 'function'

        if callable(obj):
            try:
                sig = str(inspect.signature(obj))
                sig_status = 'inspectable'
                builtins_insp_cnt += 1
            except BaseException as e:
                sig = '(...)'
                sig_status = 'non_introspectable'
                limitation = f'No inspectable signature: {type(e).__name__}: {str(e)[:80]}'
                builtins_non_insp_cnt += 1

        builtins_list.append({
            'name': name,
            'kind': kind,
            'callable': callable(obj),
            'signature': sig,
            'signature_status': sig_status,
            'doc_summary': doc,
            'limitation': limitation,
            'status': 'UNVERIFIED'
        })

    # 2. Standard Library Modules & Members Inventory
    stdlib_names = sorted(sys.stdlib_module_names)
    builtin_mods = set(sys.builtin_module_names)

    # Modules whose imports have active side effects (browser opening, terminal prints, GUI popups)
    SKIP_IMPORT = {'antigravity', 'this', 'turtle', 'idlelib'}

    # Platform classifications
    WINDOWS_MODS = {'winreg', 'msvcrt', 'winsound', '_winapi', 'nt'}
    POSIX_MODS = {'posix', 'pwd', 'grp', 'termios', 'syslog', 'pty', 'fcntl'}

    stdlib_list = []
    total_stdlib_members = 0
    total_stdlib_inspectable = 0
    total_stdlib_non_introspectable = 0

    # Suppress warnings during module imports
    warnings.simplefilter('ignore')

    for mod_name in stdlib_names:
        is_builtin = mod_name in builtin_mods
        is_win = mod_name in WINDOWS_MODS
        is_posix = mod_name in POSIX_MODS
        mod_plat = 'windows' if is_win else ('posix' if is_posix else 'all')

        if mod_name in SKIP_IMPORT:
            stdlib_list.append({
                'name': mod_name,
                'is_builtin': is_builtin,
                'can_import': False,
                'import_error': 'skipped_due_to_interactive_or_external_side_effects',
                'platform': mod_plat,
                'public_members_count': 0,
                'members': [],
                'signature_summary': {'inspectable': 0, 'non_introspectable': 0, 'not_callable': 0},
                'limitation': 'Import side-effects isolated (skipped)',
                'status': 'UNVERIFIED',
                'source_mapping_status': 'NOT_AUDITED'
            })
            continue

        can_import = False
        import_err = None
        members_data = []
        insp_cnt = 0
        non_insp_cnt = 0
        not_call_cnt = 0

        old_stdout = sys.stdout
        old_stderr = sys.stderr
        try:
            sys.stdout = io.StringIO()
            sys.stderr = io.StringIO()
            m = importlib.import_module(mod_name)
            can_import = True
            pub_names = sorted([n for n in dir(m) if not n.startswith('_')])

            for name in pub_names:
                try:
                    val = getattr(m, name)
                except BaseException as e:
                    members_data.append({
                        'name': name,
                        'kind': 'inaccessible',
                        'signature': None,
                        'signature_status': 'inaccessible',
                        'limitation': f'{type(e).__name__}: {str(e)[:80]}',
                        'status': 'UNVERIFIED'
                    })
                    continue

                kind = 'constant'
                if inspect.isclass(val):
                    kind = 'exception' if issubclass(val, BaseException) else 'type'
                elif inspect.isfunction(val) or inspect.isbuiltin(val) or inspect.ismethod(val):
                    kind = 'function'
                elif callable(val):
                    kind = 'callable_object'
                elif inspect.ismodule(val):
                    kind = 'module'

                sig = None
                sig_status = 'not_callable'
                limitation = None

                if callable(val):
                    try:
                        sig = str(inspect.signature(val))
                        sig_status = 'inspectable'
                        insp_cnt += 1
                    except BaseException as exc:
                        sig = '(...)'
                        sig_status = 'non_introspectable'
                        limitation = f'{type(exc).__name__}: {str(exc)[:80]}'
                        non_insp_cnt += 1
                else:
                    not_call_cnt += 1

                members_data.append({
                    'name': name,
                    'kind': kind,
                    'signature': sig,
                    'signature_status': sig_status,
                    'limitation': limitation,
                    'status': 'UNVERIFIED'
                })

        except BaseException as exc:
            import_err = f'{type(exc).__name__}: {str(exc)[:100]}'
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

        limitation = None
        if not can_import:
            limitation = f'Unavailable in minimal embed distribution or host OS: {import_err}'

        total_stdlib_members += len(members_data)
        total_stdlib_inspectable += insp_cnt
        total_stdlib_non_introspectable += non_insp_cnt

        stdlib_list.append({
            'name': mod_name,
            'is_builtin': is_builtin,
            'can_import': can_import,
            'import_error': import_err,
            'platform': mod_plat,
            'public_members_count': len(members_data),
            'members': members_data,
            'signature_summary': {
                'inspectable': insp_cnt,
                'non_introspectable': non_insp_cnt,
                'not_callable': not_call_cnt
            },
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
        'builtins_summary': {
            'total': len(builtins_list),
            'inspectable': builtins_insp_cnt,
            'non_introspectable': builtins_non_insp_cnt,
        },
        'stdlib_modules': stdlib_list,
        'stdlib_summary': {
            'total_modules': len(stdlib_list),
            'importable_modules': sum(1 for m in stdlib_list if m['can_import']),
            'total_members': total_stdlib_members,
            'inspectable_signatures': total_stdlib_inspectable,
            'non_introspectable_signatures': total_stdlib_non_introspectable,
        }
    }

print("__JSON_START__")
print(json.dumps(probe(), ensure_ascii=False))
print("__JSON_END__")
"""

RUDY_SOURCE_MODULE_MAP: dict[str, list[str]] = {
    "builtin_os_sys.c": ["os", "sys"],
    "builtin_sqlite.c": ["sqlite3"],
    "builtin_crypto.c": ["hashlib", "hmac"],
    "builtin_stdlib_data.c": ["bisect", "colorsys", "heapq"],
    "builtin_stdlib_math.c": ["math", "cmath"],
    "builtin_json.c": ["json"],
    "builtin_re.c": ["re"],
    "builtin_stdlib_time.c": ["time"],
    "builtin_stdlib_io.c": ["io"],
    "builtin_stdlib_asyncio.c": ["asyncio"],
    "builtin_stdlib_threading.c": ["threading"],
    "builtin_stdlib_socket.c": ["socket"],
    "builtin_stdlib_struct.c": ["struct"],
    "builtin_stdlib_random.c": ["random"],
    "builtin_stdlib_base64.c": ["base64"],
    "builtin_stdlib_csv.c": ["csv"],
    "builtin_stdlib_copy.c": ["copy"],
    "builtin_stdlib_contextlib.c": ["contextlib"],
    "builtin_stdlib_functools.c": ["functools"],
    "builtin_stdlib_itertools.c": ["itertools"],
    "builtin_stdlib_pathlib.c": ["pathlib"],
    "builtin_stdlib_tempfile.c": ["tempfile"],
    "builtin_stdlib_subprocess.c": ["subprocess"],
    "builtin_stdlib_collections.c": ["collections"],
    "builtin_stdlib_statistics.c": ["statistics"],
    "builtin_stdlib_logging.c": ["logging"],
}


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

    try:
        result = subprocess.run(
            [str(cpython_exe), "-c", ORACLE_PROBE_SCRIPT],
            text=True,
            encoding="utf-8",
            capture_output=True,
            cwd=ROOT,
            timeout=60,
            shell=False,
        )
    except subprocess.TimeoutExpired:
        raise SystemExit(f"CPython oracle inventory probe timed out after 60s at {cpython_exe}")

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

    # Map Rudy stdlib sources to module names using explicit multi-map
    source_modules: set[str] = set()
    for s in stdlib_sources:
        if s in RUDY_SOURCE_MODULE_MAP:
            source_modules.update(RUDY_SOURCE_MODULE_MAP[s])
        else:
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
            "builtins_inspectable": oracle["builtins_summary"]["inspectable"],
            "builtins_non_introspectable": oracle["builtins_summary"]["non_introspectable"],
            "stdlib_modules_total": total_stdlib,
            "stdlib_modules_importable": importable_stdlib,
            "stdlib_modules_builtin": builtin_stdlib,
            "stdlib_members_total": oracle["stdlib_summary"]["total_members"],
            "stdlib_inspectable_signatures": oracle["stdlib_summary"]["inspectable_signatures"],
            "stdlib_non_introspectable_signatures": oracle["stdlib_summary"]["non_introspectable_signatures"],
            "stdlib_modules_matched_in_rudy_sources": sum(1 for m in oracle["stdlib_modules"] if m["source_mapping_status"] == "RUDY_SOURCE_MODULE_PRESENT")
        },
        "builtins": oracle["builtins"],
        "stdlib_modules": oracle["stdlib_modules"]
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"TARGET {ns.target} BUILTINS {total_builtins} (func={functions}, type={types}, exc={exceptions}, const={constants}, inspectable={oracle['builtins_summary']['inspectable']}, non_insp={oracle['builtins_summary']['non_introspectable']})")
    print(f"STDLIB_MODULES {total_stdlib} (importable={importable_stdlib}, builtin={builtin_stdlib}, members={oracle['stdlib_summary']['total_members']}, inspectable={oracle['stdlib_summary']['inspectable_signatures']}, non_insp={oracle['stdlib_summary']['non_introspectable_signatures']})")
    print(f"MATCHED_RUDY_GLOBAL_NAMES {matched_names}")
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()
