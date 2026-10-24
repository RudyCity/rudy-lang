#!/usr/bin/env python3
"""P2-2: route the f64 linear-forward GEMM through cuBLAS (Grand Plan P2-2).

Edits src/cuda/rudy_cuda.cu (host wiring in cuda_autograd.c is NOT touched -
the engine calls rudy_cuda_linear_forward_f64, so the dispatch lives entirely
inside the DLL and the KI-1/KI-7 host-mirror contract is preserved):

  A. loader: add fn_cublasDgemm typedef + resolve "cublasDgemm_v2"
     (the _v2 suffix is load-bearing on Windows: bare "cublasDgemm" is the
     Fortran-ABI wrapper, the P2-1 lesson with cublasSgemm)
  B. new __global__ bias_add_f64_kernel (broadcast row add after gemm)
  C. rudy_cuda_linear_forward_f64 dispatch: cublasDgemm via the row-major
     identity Y_col(NxM) = W_col(NxK) x X_col(KxM), then optional bias add;
     naive fused kernel kept as documented fallback (R3 policy)
  D. comments: introspection/diag docs mention the f64 route too

Idempotent (marker check), CRLF/LF tolerant, atomic (temp + replace).
"""
import os, sys

REMOTE = os.path.join(ROOT, "src", "cuda", "rudy_cuda.cu")
MARKER = "P2-2 f64 cuBLAS routing"


def load_text(path):
    data = open(path, "rb").read()
    crlf = b"\r\n" in data
    return data.decode("utf-8"), crlf


def save_text(path, text, crlf):
    data = text.replace("\r\n", "\n")
    if crlf:
        data = data.replace("\n", "\r\n")
    tmp = path + ".tmp_p22"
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
        print("[skip] P2-2 already applied (marker present)")
        return

    # ---- Edit A1: typedef + pointer ---------------------------------------
    old = ("static fn_cublasCreate_v2 p_cublasCreate_v2 = NULL;\n"
           "static fn_cublasSgemm      p_cublasSgemm    = NULL;\n")
    new = (old +
           "typedef cublasStatus_t (*fn_cublasDgemm)(cublasHandle_t, cublasOperation_t,\n"
           "                                         cublasOperation_t, int, int, int,\n"
           "                                         const double*, const double*, int,\n"
           "                                         const double*, int, const double*,\n"
           "                                         double*, int);\n"
           "static fn_cublasDgemm      p_cublasDgemm    = NULL;\n")
    text = sub_once(text, old, new, "A1-typedef")

    # ---- Edit A2: resolve cublasDgemm_v2 ----------------------------------
    old = ('    p_cublasSgemm     = (fn_cublasSgemm)GetProcAddress(g_cublas_dll, "cublasSgemm_v2");\n'
           "    if (!p_cublasCreate_v2 || !p_cublasSgemm) return 0;\n")
    new = ('    p_cublasSgemm     = (fn_cublasSgemm)GetProcAddress(g_cublas_dll, "cublasSgemm_v2");\n'
           "    /* P2-2: the _v2 suffix is load-bearing on Windows - the bare\n"
           "     * \"cublasDgemm\" export is the Fortran-ABI wrapper (by-reference\n"
           "     * args, no handle), the exact trap P2-1 hit with cublasSgemm. */\n"
           '    p_cublasDgemm     = (fn_cublasDgemm)GetProcAddress(g_cublas_dll, "cublasDgemm_v2");\n'
           "    if (!p_cublasCreate_v2 || !p_cublasSgemm || !p_cublasDgemm) return 0;\n")
    text = sub_once(text, old, new, "A2-resolve")

    # ---- Edit B: bias_add_f64_kernel right after linear_fwd_f64_kernel ----
    old = ("        if (has_bias && B != NULL) {\n"
           "            sum += B[col];\n"
           "        }\n"
           "        Y[row * N + col] = sum;\n"
           "    }\n"
           "}\n")
    new = (old +
           "\n"
           "/* P2-2: broadcast bias add applied after the cuBLAS f64 GEMM.\n"
           " * Y[row*N+col] += B[col], matching the fused naive kernel semantics. */\n"
           "__global__ void bias_add_f64_kernel(double* Y, const double* B, int total, int N) {\n"
           "    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
           "    if (idx < total) {\n"
           "        Y[idx] += B[idx % N];\n"
           "    }\n"
           "}\n")
    text = sub_once(text, old, new, "B-bias-kernel")

    # ---- Edit C: dispatch inside rudy_cuda_linear_forward_f64 -------------
    old = ("    dim3 threads(16, 16);\n"
           "    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);\n"
           "    linear_fwd_f64_kernel<<<blocks, threads>>>(d_X, d_W, d_B, d_Y, M, K, N, has_bias);\n"
           "    cudaDeviceSynchronize();\n")
    new = ("    dim3 threads(16, 16);\n"
           "    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);\n"
           "\n"
           "    /* ---- P2-2 f64 cuBLAS routing (mirrors P2-1) -----------------------\n"
           "     * Row-major identity (see rudy_cuda_matmul_f32): Y[M,N] = X[M,K] x W[K,N]\n"
           "     * is exactly the single NON-transposed gemm\n"
           "     *         Y_col(NxM) = W_col(NxK) x X_col(KxM)\n"
           "     * with m=N, n=M, k=K, the W buffer as first operand (lda=N), the X\n"
           "     * buffer as second (ldb=K), Y written with ldc=N. Optional bias is a\n"
           "     * broadcast row-add applied by the tiny kernel above; when cuBLAS is\n"
           "     * absent (RUDY_NO_CUBLAS) or fails, the naive fused kernel below stays\n"
           "     * as the documented fallback (risk R3 policy). */\n"
           "    int gemmDone = 0;\n"
           "    if (ensureCublas()) {\n"
           "        const double alpha = 1.0, beta = 0.0;\n"
           "        cublasStatus_t st = p_cublasDgemm(g_cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,\n"
           "                                          N, M, K, &alpha, d_W, N, d_X, K, &beta, d_Y, N);\n"
           "        g_cublas_last = (int)st;\n"
           "        if (st == CUBLAS_STATUS_SUCCESS) {\n"
           "            if (has_bias && d_B != NULL) {\n"
           "                int total = M * N;\n"
           "                if (total > 0) {\n"
           "                    int bt = 256;\n"
           "                    int bb = (total + bt - 1) / bt;\n"
           "                    bias_add_f64_kernel<<<bb, bt>>>(d_Y, d_B, total, N);\n"
           "                }\n"
           "            }\n"
           "            gemmDone = 1;\n"
           "        }\n"
           "        /* any cuBLAS failure falls through to the naive kernel below */\n"
           "    }\n"
           "    if (!gemmDone) {\n"
           "        linear_fwd_f64_kernel<<<blocks, threads>>>(d_X, d_W, d_B, d_Y, M, K, N, has_bias);\n"
           "    }\n"
           "    cudaDeviceSynchronize();\n")
    text = sub_once(text, old, new, "C-dispatch")

    # ---- Edit D: comments on the introspection exports ---------------------
    old = ("/* Introspection for the harness / A/B scripts: 1 = cuBLAS GEMM will be\n"
           " * used by rudy_cuda_matmul_f32, 0 = naive kernel path. Probes lazily. */")
    new = ("/* Introspection for the harness / A/B scripts: 1 = cuBLAS GEMM will be\n"
           " * used by rudy_cuda_matmul_f32 (P2-1) and rudy_cuda_linear_forward_f64\n"
           " * (P2-2), 0 = naive kernel path. Probes lazily. */")
    text = sub_once(text, old, new, "D1-introspection")

    old = ("/* Diagnostics: low 16 bits = last cublasSgemm status (0 = success once\n"
           " * attempted), bits 16+ = loader tri-state (1 ready / -1 unavailable). */")
    new = ("/* Diagnostics: low 16 bits = last cuBLAS gemm status (Sgemm or Dgemm,\n"
           " * 0 = success once attempted), bits 16+ = loader tri-state\n"
           " * (1 ready / -1 unavailable). */")
    text = sub_once(text, old, new, "D2-diag")

    save_text(REMOTE, text, crlf)
    print("[ok] P2-2 patch applied: loader(dgemm_v2) + bias kernel + dispatch + docs")


if __name__ == "__main__":
    main()
