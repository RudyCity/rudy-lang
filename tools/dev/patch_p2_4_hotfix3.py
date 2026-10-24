#!/usr/bin/env python3
"""P2-4 hotfix 3: use-after-free for bodies larger than the initial
receive buffer.

patch_p2_4_serving.py made the receive buffer GROW (realloc) for bodies
between 512 KB and the 16 MB limit. But `bodyStart` was captured in the
first recv loop, BEFORE the realloc - after a realloc it dangles, so
`reqBody` pointed into freed memory: large requests were "parsed" from
garbage and silently fell back to the empty/"test" input path.

Fix: derive reqBody from the CURRENT buffer by re-finding the header
separator after the body-completion phase (also cleans up the old
expression that mixed a stale pointer with a fresh strstr).
Idempotent. Run from repo root: python tools/dev/patch_p2_4_hotfix3.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH = os.path.join(ROOT, "src", "ai", "ai_serving.c")

OLD = '        const char* reqBody = bodyStart ? (bodyStart + (strstr(rxBuf, "\\r\\n\\r\\n") ? 4 : 2)) : "";'
NEW = r'''        /* P2-4: re-derive the body pointer from the CURRENT buffer - the
           receive buffer may have been realloc'd while completing a large
           body, which would leave the old bodyStart dangling. */
        const char* sepHdr = strstr(rxBuf, "\r\n\r\n");
        const char* reqBody = "";
        if (sepHdr) {
            reqBody = sepHdr + 4;
        } else {
            sepHdr = strstr(rxBuf, "\n\n");
            if (sepHdr) reqBody = sepHdr + 2;
        }'''

src = open(PATH, "r", encoding="utf-8", newline="").read()
work = src.replace("\r\n", "\n")

if NEW in work:
    print("ALREADY FIXED - nothing to do")
    sys.exit(0)

n = work.count(OLD)
assert n == 1, "expected exactly 1 occurrence of old reqBody line, got %d" % n
work = work.replace(OLD, NEW)

out = work.replace("\n", "\r\n") if "\r\n" in src else work
with open(PATH, "w", encoding="utf-8", newline="") as f:
    f.write(out)
print("HOTFIX3 APPLIED")
