#!/usr/bin/env python3
"""P2-4 hotfix 1: three follow-ups to patch_p2_4_serving.py
1. /v1/models registry branch: my replacement re-declared `time_t now`
   that the original code already declared inside the same block (C2374).
2. C4125 warnings: digit-first ANSI escape tags ("\\033413") -> "--413" /
   "--400" (matches the existing "--> POST" log convention).
Idempotent. Run from repo root: python tools/dev/patch_p2_4_hotfix.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH = os.path.join(ROOT, "src", "ai", "ai_serving.c")

src = open(PATH, "r", encoding="utf-8", newline="").read()
work = src.replace("\r\n", "\n")
changed = 0

FIX_NOW = ("                time_t now = time(NULL);\n"
           "                time_t now = time(NULL);\n"
           "                /* P2-4: registry listing",
           "                time_t now = time(NULL);\n"
           "                /* P2-4: registry listing")
FIX_413 = (r'printf("\033[%s]\033 \033413\033',
           r'printf("\033[%s]\033 \033--413\033')
FIX_400 = (r'printf("\033[%s]\033 \033400\033',
           r'printf("\033[%s]\033 \033--400\033')

for old, new in (FIX_NOW, FIX_413, FIX_400):
    if old in work:
        assert work.count(old) == 1, "expected exactly 1 occurrence: %s..." % old[:44]
        work = work.replace(old, new)
        changed += 1
        print("fixed: %s..." % old[:44])
    elif new in work:
        print("skip (already fixed): %s..." % new[:44])
    else:
        print("WARN: neither pattern found: %s..." % old[:44])

if changed == 0:
    print("NOTHING TO DO")
    sys.exit(0)

out = work.replace("\n", "\r\n") if "\r\n" in src else work
with open(PATH, "w", encoding="utf-8", newline="") as f:
    f.write(out)
print("HOTFIX APPLIED (%d change(s))" % changed)
