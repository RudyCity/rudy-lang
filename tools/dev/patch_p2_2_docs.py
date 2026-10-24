#!/usr/bin/env python3
"""P2-2 docs: add the repro_p22_cublas_f64.rdy entry to benchmarks/README.md.

One edit, anchored right after the P2-1 repro entry. Idempotent, CRLF-tolerant,
atomic.
"""
import os

REMOTE = os.path.join(ROOT, "benchmarks", "README.md")
MARKER = "repro_p22_cublas_f64.rdy"


def load_text(path):
    data = open(path, "rb").read()
    crlf = b"\r\n" in data
    return data.decode("utf-8"), crlf


def save_text(path, text, crlf):
    data = text.replace("\r\n", "\n")
    if crlf:
        data = data.replace("\n", "\r\n")
    tmp = path + ".tmp_p22doc"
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
        print("[skip] P2-2 docs already applied (marker present)")
        return

    old = ("  set `RUDY_NO_CUBLAS=1` to force the naive path for A/B comparisons\n"
           "  (1024^3 end-to-end: cuBLAS ~2.9 ms vs naive ~5.2 ms on the RTX 3070 Ti).\n")
    new = (old +
           "- `repro_p22_cublas_f64.rdy` — cuBLAS f64 GEMM (P2-2): all-ones\n"
           "  `tensor @` at 64^3 / 256^3 / 512^3 must read max == min == K exactly\n"
           "  (the GPU route triggers at M*K*N >= 131072 in `tensorMatmul`). Run\n"
           "  after touching `src/cuda/rudy_cuda.cu`. The f64 route is OPT-IN:\n"
           "  `RUDY_CUBLAS_F64=1` enables `cublasDgemm_v2` (resolved by its `_v2`\n"
           "  suffix — the bare export is the Fortran ABI, the P2-1 trap).\n"
           "  Default stays the naive kernel: measured on the RTX 3070 Ti\n"
           "  (zero-copy ctypes A/B, random data, best-of-20) cuBLAS DP loses\n"
           "  3-9% at every probed size (1024^3 14.2 vs 13.4 ms; 512x1024x4096\n"
           "  27.2 vs 25.0 ms; 2048^3 89.0 vs 86.2 ms) — GeForce FP64 is 1/64\n"
           "  rate with no DP tensor cores. Both routes agree with numpy to\n"
           "  rel ~1e-15 (bias included, bitwise on small exact cases);\n"
           "  `RUDY_NO_CUBLAS=1` still kills every cuBLAS route including an\n"
           "  opt-in f64 one.\n")
    text = sub_once(text, old, new, "readme-p22-entry")

    save_text(REMOTE, text, crlf)
    print("[ok] P2-2 docs entry added")


if __name__ == "__main__":
    main()
