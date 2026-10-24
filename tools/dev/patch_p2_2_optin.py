#!/usr/bin/env python3
"""P2-2 round 2: make the f64 cuBLAS route OPT-IN (RUDY_CUBLAS_F64=1).

Measured finding (RTX 3070 Ti, zero-copy ctypes A/B, random data, best-of-20):
cuBLAS DGEMM loses to the naive kernel at every probed size:
  1024^3        14.17 vs 13.39 ms  (+6% slower)
  512x1024x4096 27.18 vs 25.01 ms  (+9% slower)
  2048^3        88.95 vs 86.17 ms  (+3% slower)
Physically: GA104 FP64 = 1/64 FP32 rate, no DP tensor cores, and NVIDIA
tunes DGEMM for datacenter parts. Routing f64 through cuBLAS by default
would therefore regress the owner's machine. Policy R3 (never regress):
default stays naive; the route becomes opt-in for strong-FP64 machines.

Edits src/cuda/rudy_cuda.cu:
  E. cublasF64Enabled() helper (cached env probe)
  F. dispatch guard: ensureCublas() && cublasF64Enabled()
  G. new introspection export rudy_cuda_cublas_f64_available()

Idempotent (marker check), CRLF/LF tolerant, atomic.
"""
import os

REMOTE = os.path.join(ROOT, "src", "cuda", "rudy_cuda.cu")
MARKER = "cublasF64Enabled"


def load_text(path):
    data = open(path, "rb").read()
    crlf = b"\r\n" in data
    return data.decode("utf-8"), crlf


def save_text(path, text, crlf):
    data = text.replace("\r\n", "\n")
    if crlf:
        data = data.replace("\n", "\r\n")
    tmp = path + ".tmp_p22r2"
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
        print("[skip] P2-2 round-2 already applied (marker present)")
        return

    # ---- Edit E: opt-in helper after the ensureCublas block ----------------
    old = ("#else\n"
           "/* Non-Windows builds of this DLL do not exist today (nvcc -shared is the only\n"
           " * build path); keep the stub so the .cu still compiles everywhere. */\n"
           "static int ensureCublas(void) { return 0; }\n"
           "#endif\n")
    new = (old +
           "\n"
           "/* P2-2 perf finding (RTX 3070 Ti, zero-copy ctypes A/B, random data,\n"
           " * best-of-20): cuBLAS DGEMM loses to the naive kernel by 3-9% at every\n"
           " * probed size on GeForce (FP64 = 1/64 FP32 rate, no DP tensor cores,\n"
           " * DGEMM tuned for datacenter parts). Default therefore stays naive;\n"
           " * RUDY_CUBLAS_F64=1 opts in to the cuBLAS f64 route for machines with\n"
           " * strong FP64. RUDY_NO_CUBLAS=1 still kills every cuBLAS route. */\n"
           "static int cublasF64Enabled(void) {\n"
           "    static int cached = -1;\n"
           "    if (cached == -1) cached = (getenv(\"RUDY_CUBLAS_F64\") != NULL) ? 1 : 0;\n"
           "    return cached;\n"
           "}\n")
    text = sub_once(text, old, new, "E-optin-helper")

    # ---- Edit F: guard the dispatch ----------------------------------------
    old = ("    int gemmDone = 0;\n"
           "    if (ensureCublas()) {\n"
           "        const double alpha = 1.0, beta = 0.0;\n")
    new = ("    int gemmDone = 0;\n"
           "    if (ensureCublas() && cublasF64Enabled()) {\n"
           "        const double alpha = 1.0, beta = 0.0;\n")
    text = sub_once(text, old, new, "F-guard")

    # ---- Edit G: introspection export ---------------------------------------
    old = ("RUDY_CUDA_EXPORT int rudy_cuda_cublas_available(void) {\n"
           "    return ensureCublas();\n"
           "}\n")
    new = (old +
           "\n"
           "/* 1 = the f64 linear-forward GEMM will route through cublasDgemm\n"
           " * (requires cuBLAS present AND RUDY_CUBLAS_F64=1; default is the naive\n"
           " * kernel per the P2-2 perf finding). */\n"
           "RUDY_CUDA_EXPORT int rudy_cuda_cublas_f64_available(void) {\n"
           "    return (ensureCublas() && cublasF64Enabled()) ? 1 : 0;\n"
           "}\n")
    text = sub_once(text, old, new, "G-introspection")

    save_text(REMOTE, text, crlf)
    print("[ok] P2-2 round-2 applied: f64 route now opt-in via RUDY_CUBLAS_F64=1")


if __name__ == "__main__":
    main()
