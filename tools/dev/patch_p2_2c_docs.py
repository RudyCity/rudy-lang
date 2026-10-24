#!/usr/bin/env python3
"""P2-2c docs: append the residency auto-pin entry to benchmarks/README.md
after the Residency finding bullet. Idempotent via marker repro_p22c."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARK = "repro_p22c_residency.rdy"

ENTRY = """- **P2-2c residency auto-pin (opt-in `RUDY_CUDA_RESIDENT=1`)**: host
  tensors are pinned to persistent device mirrors on first CUDA-op
  contact (same machinery as an explicit `.cuda()` — device-authoritative
  mirror, KI-1b mirror-back for kernel outputs, destructor frees via
  `cudaAutogradFree`; RMDL quant buffers are never touched). Repeated
  ops stop paying per-call cudaMalloc+H2D+free staging. Default (env
  unset) is a strict no-op: zero behavioral change. `MARKER`: a
  deterministic 20-step 2-layer AdamW loop with every matmul exactly at
  the 131072-element CUDA threshold, so both modes run identical kernels —
  outputs match bit-for-bit and the loop runs 4.3x faster
  (1507 -> 348 ms on the RTX 3070 Ti). Regression: `repro_ki1b`
  (ratio 2.0), `repro_ki7`, `testDistillRetrainSuite` green in both
  modes. Caveats (same class as manual `.cuda()`): raw host writes to a
  pinned tensor are not propagated to the device copy; pinned tensors
  hold VRAM until freed; `RUDY_NO_CUBLAS` interacts only with the
  cuBLAS route, not with residency.
"""


def main() -> int:
    p = os.path.join(ROOT, "benchmarks", "README.md")
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        t = f.read()
    if MARK in t:
        print("= benchmarks/README.md: P2-2c entry already present")
        return 0
    anchor = "\n- `repro_p23_rmdl_roundtrip.rdy`"
    if t.count(anchor) != 1:
        print(f"E: anchor {t.count(anchor)}x (expected 1)")
        return 1
    entry = ENTRY.replace("MARKER", MARK)
    t = t.replace(anchor, "\n" + entry + anchor, 1)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(t)
    print("+ benchmarks/README.md: P2-2c residency entry inserted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
