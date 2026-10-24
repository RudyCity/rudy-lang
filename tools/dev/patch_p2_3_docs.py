#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2-3 docs: add the repro entry to benchmarks/README.md (CRLF-tolerant, idempotent)."""
import io
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
p = os.path.join(ROOT, "benchmarks", "README.md")
with io.open(p, "r", encoding="utf-8", newline="") as f:
    t = f.read()

MARK = "repro_p23_rmdl_roundtrip"
if MARK in t:
    print("[skip:p23-doc-entry]")
    raise SystemExit(0)

eol = "\r\n" if "\r\n" in t[:4000] else "\n"
ENTRY = eol.join([
    "- `repro_p23_rmdl_roundtrip.rdy` — RMDL v1 spec round-trip (P2-3):",
    "  export -> export of the same model is byte-identical except the",
    "  header timestamp; load + inference parity; re-exporting a loaded",
    "  model keeps magic/version/precision (the loader may materialize",
    "  extra tensor slots — loader semantics, see docs/rmdl-spec.md",
    "  section 11). Companion one-shot negative checks verified the",
    "  refuse-future policy: a version=999 file is refused cleanly by",
    "  the engine (`rmdlLoadModel` stdio + mmap) and the CLI paths, with",
    "  the error naming both versions — an early draft of the mmap",
    "  refusal dereferenced the header after `rmdlMmapClose`",
    "  (use-after-unmap SIGSEGV); fixed by copying the version first.",
    "  GGUF -> RMDL -> GGUF on models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "  keeps structural parity (291 tensors, 26 kvs both ways; mid-file",
    "  flags 0x00490000 = Q4_0+MIXED_PRECISION+NOISE_OPTIMIZED — the",
    "  `q4_k_m` alias target); bit-stability is NOT expected on K-quant",
    "  inputs (dequant+requant, spec section 11). Format reference:",
    "  `docs/rmdl-spec.md` (frozen spec, doc-wins rule).",
])
ANCHOR = "## Regression gate (P1-2)"
i = t.find(ANCHOR)
if i < 0:
    print("[ANCHOR-MISS]")
    raise SystemExit(1)
t = t[:i] + ENTRY + eol + eol + t[i:]
tmp = p + ".p23tmp"
with io.open(tmp, "w", encoding="utf-8", newline="") as f:
    f.write(t)
os.replace(tmp, p)
print("[ok:p23-doc-entry]")
