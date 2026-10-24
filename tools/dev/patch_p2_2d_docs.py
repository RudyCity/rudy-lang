#!/usr/bin/env python3
"""P2-2d docs: benchmarks/README.md entry + KNOWN-ISSUES KI-21/KI-22.
Idempotent (marker: "P2-2d" / "KI-21")."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORT = []


def rd(rel):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as f:
        return f.read()


def wr(rel, text):
    with open(os.path.join(ROOT, rel), "w", encoding="utf-8", newline="") as f:
        f.write(text)


# ---- benchmarks/README.md -------------------------------------------------
P = "benchmarks/README.md"
t = rd(P)
if "P2-2d" in t:
    REPORT.append(f"SKIP  {P}: already patched")
else:
    anchor = "cuBLAS route, not with residency."
    n = t.count(anchor)
    if n != 1:
        REPORT.append(f"SKIP  {P}: anchor count {n} != 1")
        sys.exit(1)
    entry = anchor + """

### P2-2d — residency budget + LRU eviction + wrapper auto-pin (`repro_p22d_residency_budget.rdy`)

  Extends P2-2c with a hard VRAM cap for pinned mirrors and auto-pins on
  the remaining dispatch surfaces. `RUDY_CUDA_RESIDENT_BUDGET` (MB, needs
  `RUDY_CUDA_RESIDENT=1`) caps total tracked mirror bytes; when a new pin
  would exceed the budget, the least-recently-used mirror is evicted
  (device sync, host-mirror refresh, detach, free) and that tensor simply
  falls back to per-call staging until its next CUDA op re-pins it.
  Budget 0/unset keeps P2-2c behavior. SDPA (and the FA2 delegation
  path) auto-pin q/k/v/mask; embedding forward auto-pins the weight
  mirror; `torch.apply_rotary_emb` serves cos/sin tables from a
  device-resident cache (4 round-robin slots, bytes accounted into the
  budget) instead of rebuilding + staging them per call.
  `repro_p22d_residency_budget.rdy` runs three modes (DEFAULT /
  RESIDENT / RESIDENT+BUDGET=1MB) and requires every metric
  bit-identical across modes — eviction changes placement, never
  results (loss 0.912 -> 0.0137 identical in all three; LRU evictions
  visible with `RUDY_CUDA_RESIDENT_DEBUG=1`; budget mode pays ~10%
  eviction overhead in the churn loop)."""
    t = t.replace(anchor, entry, 1)
    wr(P, t)
    REPORT.append(f"OK    {P}: P2-2d entry")

# ---- benchmarks/KNOWN-ISSUES.md -------------------------------------------
P = "benchmarks/KNOWN-ISSUES.md"
t = rd(P)
if "KI-21" in t:
    REPORT.append(f"SKIP  {P}: already patched")
else:
    t += """

## KI-21 — elem-math on a `.to("cuda")` tensor with freed host buffer segfaults — **OPEN** (found 2026-10-25, pre-existing)

- Symptom: `q = torch.randn([2, 4, 8]).to("cuda"); r = q * 0.3` (or any
  elementwise mul/add) crashes with SIGSEGV when the host mirror was
  freed by the device move; ops fed through wrappers with a KI-7 mirror
  refresh (norm/linear/sdpa) are unaffected.
- Workaround: materialize once after the move — `w = q.sum().item()` —
  which re-allocates the host buffer (`cudaTensorSyncToHost`).
- Found while writing `repro_p22d_residency_budget.rdy`; reproducible on
  HEAD (85a7f01+P2-2d) with residency DISABLED, so it is not a P2-2d
  regression. Fix direction: elem-math native should dispatch on
  `onGpu && gpuPointer` without dereferencing `data`.

## KI-22 — `F.flash_attention_2` native segfaults on every call — **OPEN** (found 2026-10-25, pre-existing)

- Symptom: `F.flash_attention_2(q, k, v)` (2D or 3D, with or without an
  explicit `is_causal`) crashes with SIGSEGV in the native wrapper;
  `F.sdpa` with identical tensors works and is bit-stable.
- The crash is independent of P2-2d (residency disabled). The C-level
  `cudaFlashAttention2Forward` delegation to `cudaSDPAForward` is
  unaffected — only the script-facing native entry crashes.
- Interim guidance: use `F.sdpa`; the P2-2d SDPA auto-pin covers the
  FA2 delegation route inside `cudaSDPAForward`.
"""
    wr(P, t)
    REPORT.append(f"OK    {P}: KI-21/KI-22 entries")

print("== patch_p2_2d_docs ==")
for line in REPORT:
    print(line)
sys.exit(0)
