#!/usr/bin/env python3
"""P2-4 hotfix 5: the per-item embedding object was never closed.

When renderEmbeddingArray was refactored into renderEmbeddingArrayJson
(streaming straight into the shared builder), the closing `}` of each
`{"object":"embedding","index":N,"embedding":[...]}` item was lost, so
the response looked like ...[0.403294]],"model" and every /v1/embeddings
response failed strict JSON parsing ("Expecting ',' delimiter" at the
position where `}` should have been).
Idempotent. Run from repo root: python tools/dev/patch_p2_4_hotfix5.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH = os.path.join(ROOT, "src", "ai", "ai_serving.c")

OLD = r'''        jbAppendFmt(&rb, "{\"object\":\"embedding\",\"index\":%d,\"embedding\":", i);
        if (!renderEmbeddingArrayJson(&rb, embVal)) oom = true;
    }'''
NEW = r'''        jbAppendFmt(&rb, "{\"object\":\"embedding\",\"index\":%d,\"embedding\":", i);
        if (!renderEmbeddingArrayJson(&rb, embVal)) oom = true;
        jbAppendStr(&rb, "}");
    }'''

src = open(PATH, "r", encoding="utf-8", newline="").read()
work = src.replace("\r\n", "\n")

if NEW in work:
    print("ALREADY FIXED - nothing to do")
    sys.exit(0)

assert work.count(OLD) == 1, "anchor not found exactly once"
work = work.replace(OLD, NEW)

out = work.replace("\n", "\r\n") if "\r\n" in src else work
with open(PATH, "w", encoding="utf-8", newline="") as f:
    f.write(out)
print("HOTFIX5 APPLIED")
