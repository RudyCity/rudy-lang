#!/usr/bin/env python3
"""P2-2b docs: extend the P2-2 README entry with backward routing + residency.

One edit, anchored at the tail of the P2-2 bullet added in Task 14.
Idempotent, CRLF-tolerant, atomic.
"""
import os

REMOTE = os.path.join(ROOT, "benchmarks", "README.md")
MARKER = "P2-2b"


def load_text(path):
    data = open(path, "rb").read()
    crlf = b"\r\n" in data
    text = data.decode("utf-8").replace("\r\n", "\n")
    return text, crlf


def save_text(path, text, crlf):
    data = text.replace("\r\n", "\n")
    if crlf:
        data = data.replace("\n", "\r\n")
    tmp = path + ".tmp_p22bdoc"
    with open(tmp, "wb") as f:
        f.write(data.encode("utf-8"))
    os.replace(tmp, path)


def sub_once(text, old, new, tag):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"[{tag}] anchor count={n} (need 1): {old[:70]!r}")
    return text.replace(old, new)


def main():
    text, crlf = load_text(REMOTE)
    if MARKER in text:
        print("[skip] P2-2b docs already applied (marker present)")
        return

    old = ("  rate with no DP tensor cores. Both routes agree with numpy to\n"
           "  rel ~1e-15 (bias included, bitwise on small exact cases);\n"
           "  `RUDY_NO_CUBLAS=1` still kills every cuBLAS route including an\n"
           "  opt-in f64 one.\n")
    new = (old +
           "- **P2-2b backward**: the same opt-in also routes the linear\n"
           "  BACKWARD gemms (`dX = dY@W^T` via OP_T/OP_N, `dW = dY^T@X` via\n"
           "  OP_N/OP_T) through `cublasDgemm` with beta=1.0 — the naive\n"
           "  kernels accumulate (`+=`), and KI-1b grad-doubling depends on\n"
           "  it (verified: two calls on the same buffers double exactly,\n"
           "  rel ~1e-15, all three env modes). dB keeps the shared\n"
           "  column-reduction kernel; any cuBLAS failure falls back to the\n"
           "  naive kernel per output. `repro_ki1b.rdy` +\n"
           "  `testDistillRetrainSuite` stay green in both modes.\n"
           "- **Residency finding (measured, 512^3 f64, best-of-30)**:\n"
           "  GPU-resident tensors (`.cuda()`) run `tensor @` ~2x faster than\n"
           "  host tensors (resident 1.0 ms vs staged 2.0 ms naive; 2.0 vs 3.0\n"
           "  with the cuBLAS opt-in) — the DLL stages device copies +\n"
           "  cudaMalloc/free per call for host tensors, residency skips all\n"
           "  of it (only the KI-1 mirror D2H remains). Keep training-loop\n"
           "  weights/activations on the GPU.\n")
    text = sub_once(text, old, new, "readme-p22b-entry")

    save_text(REMOTE, text, crlf)
    print("[ok] P2-2b docs entry added")


if __name__ == "__main__":
    main()
