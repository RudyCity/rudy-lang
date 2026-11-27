#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Repo hygiene for rudy-lang: tmp cleanup + personal-path sanitization +
README Credits & Attribution. Idempotent; safe to re-run.
Runs on the remote machine; paths derived from __file__ (tools/dev/ -> repo root)."""
import glob
import json
import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tools/dev/ -> repo root
report = {"tmp_removed": [], "dirs_removed": [], "path_fixed": [],
          "gitignore": False, "readme_credits": False, "readme_license_note": False,
          "errors": []}


def A(p):
    return os.path.join(ROOT, *p.split("/"))


# ---------- 1. tmp / junk cleanup ----------
for f in glob.glob(A("rudy_tmp_*.tmp")) + [A("test_autoheal_tmp.rmdl")]:
    try:
        if os.path.exists(f):
            os.remove(f)
            report["tmp_removed"].append(os.path.basename(f))
    except OSError as e:
        report["errors"].append("locked: %s (%s)" % (os.path.basename(f), e.errno))

for d in ["benchmarks/__pycache__", "fuzz/differential/__pycache__", "fuzz/differential/out"]:
    if os.path.isdir(A(d)):
        shutil.rmtree(A(d), ignore_errors=True)
        if not os.path.isdir(A(d)):
            report["dirs_removed"].append(d)
        else:
            report["errors"].append("dir busy: %s" % d)

# ---------- 2. personal-path sanitization (absolute checkout -> portable) ----------
PAT = re.compile(r'^(?P<var>ROOT|REMOTE)\s*=\s*r"[A-Za-z]:\\{1,4}[^"]*\\{1,4}rudy-lang(?P<rest>[^"]*)"\s*$')


def sanitize_py(path):
    with open(path, "r", encoding="utf-8", newline="") as fh:
        src = fh.read()
    eol = "\r\n" if "\r\n" in src[:2000] else "\n"
    lines = src.splitlines()
    need_os = not re.search(r'^\s*import os\b', src, re.M)
    changed = False
    for i, ln in enumerate(lines):
        m = PAT.match(ln)
        if not m:
            continue
        var, rest = m.group("var"), m.group("rest")
        parts = [p for p in rest.split("\\") if p]
        if var == "ROOT" and not parts:
            new = ("ROOT = os.path.dirname(os.path.dirname(os.path.dirname("
                   "os.path.abspath(__file__))))")
        elif var == "ROOT":
            new = ("ROOT = os.path.join(os.path.dirname(os.path.dirname("
                   "os.path.dirname(os.path.abspath(__file__)))), " +
                   ", ".join('"%s"' % p for p in parts) + ")")
        else:
            new = "REMOTE = os.path.join(ROOT, " + ", ".join('"%s"' % p for p in parts) + ")"
        if need_os:
            lines[i:i] = ["import os", new]
            need_os = False
        else:
            lines[i] = new
        changed = True
    if changed:
        out = eol.join(lines)
        if src.endswith(("\n", "\r\n")):
            out += eol
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(out)
    return changed


for rel in ["tools/dev/fix_c4701.py",
            "tools/dev/patch_p2_1_cublas.py",
            "tools/dev/patch_p2_1_diag.py",
            "tools/dev/patch_p2_2b_bwd.py",
            "tools/dev/patch_p2_2b_docs.py",
            "tools/dev/patch_p2_2_cublas_f64.py",
            "tools/dev/patch_p2_2_docs.py",
            "tools/dev/patch_p2_2_hotfix.py",
            "tools/dev/patch_p2_2_optin.py"]:
    p = A(rel)
    if os.path.exists(p):
        try:
            if sanitize_py(p):
                report["path_fixed"].append(rel)
        except Exception as e:
            report["errors"].append("%s: %r" % (rel, e))

bat = A("tools/dev/build_cuda_p21.bat")
if os.path.exists(bat):
    with open(bat, "r", encoding="utf-8", errors="replace") as fh:
        src = fh.read()
    if re.search(r'[A-Za-z]:\\{1,4}[^"\n]*\\{1,4}rudy-lang', src):
        src = re.sub(r'cd /d [A-Za-z]:\\{1,4}[^"\n]*\\{1,4}rudy-lang', 'cd /d "%~dp0..\\\\.."', src)
        with open(bat, "w", encoding="utf-8", newline="") as fh:
            fh.write(src)
        report["path_fixed"].append("tools/dev/build_cuda_p21.bat")

gp = A("GRAND_PLAN.md")
if os.path.exists(gp):
    with open(gp, "r", encoding="utf-8", newline="") as fh:
        src = fh.read()
    if re.search(r'[A-Za-z]:\\{1,4}[^"\n]*\\{1,4}rudy-lang', src):
        src = re.sub(r'[A-Za-z]:\\{1,4}[^"\n]*\\{1,4}rudy-lang', str(ROOT), src)
        with open(gp, "w", encoding="utf-8", newline="") as fh:
            fh.write(src)
        report["path_fixed"].append("GRAND_PLAN.md")

# ---------- 3. .gitignore: keep machine-metadata bench runs local ----------
gi = A(".gitignore")
with open(gi, "r", encoding="utf-8", newline="") as fh:
    gi_src = fh.read()
if "benchmarks/results/run_" not in gi_src:
    eol = "\r\n" if "\r\n" in gi_src[:2000] else "\n"
    with open(gi, "a", encoding="utf-8", newline="") as fh:
        fh.write(eol + "# Local benchmark result files carry machine metadata"
                     " (hostname/CPU); keep untracked" + eol +
                 "benchmarks/results/run_*.json" + eol)
    report["gitignore"] = True

# ---------- 4. README: Credits & Attribution + license third-party note ----------
CREDITS = [
    "## \U0001F64F Credits & Attribution",
    "",
    "RudyLang's language core is implemented primarily in C11; third-party libraries and",
    "submodules are used for selected integrations. Project ideas, interfaces, and bundled",
    "upstream components are credited below:",
    "",
    "* **Python** (\u00A9 Python Software Foundation, [PSF License](https://docs.python.org/3/license.html)) \u2014",
    "  dynamic semantics, significant-whitespace syntax, and the standard-library module naming",
    "  (`sys`, `os`, `json`, `asyncio`, ...). Rudy is an independent project: it is **not** affiliated",
    "  with, certified by, or endorsed by the Python Software Foundation; \"Python\" and the Python",
    "  logos are trademarks of the PSF.",
    "* **Crafting Interpreters (clox) \u2014 Robert Nystrom** ([MIT](https://github.com/munificent/craftinginterpreters)) \u2014",
    "  the classic bytecode-compiler + stack-VM architecture tradition that Rudy's core interpreter",
    "  follows.",
    "* **PyTorch** (BSD-3-Clause) & **NumPy** (BSD-3-Clause) \u2014 the `torch`, `torch.linalg`, and `nn`",
    "  APIs mirror their well-known interfaces so Python users feel at home; every kernel underneath",
    "  is 100% native C11 / CUDA / AVX2.",
    "* **QuickJS-NG** (MIT) \u2014 the embedded JavaScript engine behind `import quickjs` / `import js`",
    "  and the React SSR bridge, vendored as a git submodule at `third_party/quickjs` under its own",
    "  license.",
    "* **llama.cpp** (MIT) \u2014 GGUF model loading and local LLM inference, vendored as a git submodule",
    "  at `third_party/llama.cpp` under its own license.",
    "* **SQLite3** (Public Domain) \u2014 the embedded SQL database engine.",
    "* **flutter doctor / npm doctor** \u2014 the inspiration for the `rudy doctor` environment auditor.",
    "",
    "Third-party components including `third_party/quickjs`, `third_party/llama.cpp`, and",
    "`third_party/onnxruntime` retain their **own licenses and copyright notices** and are not",
    "relicensed under Apache-2.0. See [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md),",
    "and upstream license files. Node.js packages under `examples/*/node_modules/` are local build-time",
    "dependencies of those examples only and are never committed. PyTorch, NumPy, QuickJS, llama.cpp,",
    "SQLite, Flutter, npm, and other product names referenced in this repository belong to their",
    "respective owners and are used for identification and interoperability purposes only.",
]

rm = A("README.md")
with open(rm, "r", encoding="utf-8", newline="") as fh:
    src = fh.read()
eol = "\r\n" if "\r\n" in src[:2000] else "\n"
lines = src.split(eol)

if not any(l.strip() == "## \U0001F64F Credits & Attribution" for l in lines):
    for i, l in enumerate(lines):
        if l.strip().startswith("#") and "License & Author" in l:
            lines[i:i] = CREDITS + [""]
            report["readme_credits"] = True
            break

NOTE = ("Third-party trademarks belong to their respective owners; see the "
        "**Credits & Attribution** section for the vendored-component licensing summary.")
if NOTE not in src:
    for i, l in enumerate(lines):
        if "distributed under the **Apache License, Version 2.0**" in l:
            lines[i + 1:i + 1] = ["", NOTE]
            report["readme_license_note"] = True
            break

if report["readme_credits"] or report["readme_license_note"]:
    out = eol.join(lines)
    if src.endswith(("\n", "\r\n")):
        out += eol
    with open(rm, "w", encoding="utf-8", newline="") as fh:
        fh.write(out)

print(json.dumps(report, ensure_ascii=True))
