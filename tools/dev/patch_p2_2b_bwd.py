#!/usr/bin/env python3
"""P2-2b: cuBLAS routing for the f64 linear BACKWARD gemms (opt-in, same env).

Edits src/cuda/rudy_cuda.cu:
  H. rudy_cuda_linear_backward_f64 dispatch: dX via gemm(OP_T,OP_N,K,M,N),
     dW via gemm(OP_N,OP_T,N,K,M), both beta=1.0 (the naive kernels do
     `+=`, and KI-1b grad-doubling depends on that); dB keeps the shared
     column-reduction kernel; per-output naive fallback on cuBLAS failure
  I. introspection comment updated to mention the backward route

Adapters verified against the cuBLAS stored-matrix conventions:
  dX[M,K] = dY[M,N] x W[K,N]^T  ->  dX'(KxM) = (W')^T(KxN) x dY'(NxM)
      cublasDgemm(OP_T, OP_N, K, M, N, W lda=N, dY ldb=N, dX ldc=K)
  dW[K,N] = dY[M,N]^T x X[M,K]  ->  dW'(NxK) = dY'(NxM) x (X')^T(MxK)
      cublasDgemm(OP_N, OP_T, N, K, M, dY lda=N, X ldb=K, dW ldc=N)

Idempotent (marker check), CRLF/LF tolerant, atomic.
"""
import os

REMOTE = os.path.join(ROOT, "src", "cuda", "rudy_cuda.cu")
MARKER = "P2-2b backward cuBLAS routing"


def load_text(path):
    data = open(path, "rb").read()
    crlf = b"\r\n" in data
    return data.decode("utf-8"), crlf


def save_text(path, text, crlf):
    data = text.replace("\r\n", "\n")
    if crlf:
        data = data.replace("\n", "\r\n")
    tmp = path + ".tmp_p22b"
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
        print("[skip] P2-2b already applied (marker present)")
        return

    # ---- Edit H: dispatch inside rudy_cuda_linear_backward_f64 -------------
    old = ("    dim3 threads(16, 16);\n"
           "\n"
           "    // 1. dX = dY @ W^T\n"
           "    if (dX != NULL && d_W != NULL && d_dY != NULL) {\n"
           "        dim3 blocks_dx((K + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);\n"
           "        linear_bwd_dx_f64_kernel<<<blocks_dx, threads>>>(d_dY, d_W, d_dX, M, K, N);\n"
           "    }\n"
           "\n"
           "    // 2. dW = X^T @ dY\n"
           "    if (dW != NULL && d_X != NULL && d_dY != NULL) {\n"
           "        dim3 blocks_dw((N + threads.x - 1) / threads.x, (K + threads.y - 1) / threads.y);\n"
           "        linear_bwd_dw_f64_kernel<<<blocks_dw, threads>>>(d_X, d_dY, d_dW, M, K, N);\n"
           "    }\n"
           "\n"
           "    // 3. dB = sum(dY, dim=0)\n"
           "    if (has_bias && dB != NULL && d_dY != NULL) {\n"
           "        int threads_db = 256;\n"
           "        int blocks_db = (N + threads_db - 1) / threads_db;\n"
           "        linear_bwd_db_f64_kernel<<<blocks_db, threads_db>>>(d_dY, d_dB, M, N);\n"
           "    }\n"
           "\n"
           "    cudaDeviceSynchronize();\n")
    new = ("    dim3 threads(16, 16);\n"
           "\n"
           "    /* ---- P2-2b backward cuBLAS routing (opt-in, same RUDY_CUBLAS_F64=1)\n"
           "     * Grad-accumulation semantics: the naive kernels do `+=`, so the\n"
           "     * cuBLAS path must use beta=1.0 on both gemms (KI-1b grad-doubling\n"
           "     * depends on it). Row-major adapters (master identity, see\n"
           "     * rudy_cuda_matmul_f32):\n"
           "     *   dX[M,K] = dY[M,N] x W[K,N]^T\n"
           "     *     -> dX'(KxM) = (W')^T(KxN) x dY'(NxM): gemm(OP_T, OP_N,\n"
           "     *        K,M,N; d_W lda=N, d_dY ldb=N, d_dX ldc=K)\n"
           "     *   dW[K,N] = dY[M,N]^T x X[M,K]\n"
           "     *     -> dW'(NxK) = dY'(NxM) x (X')^T(MxK): gemm(OP_N, OP_T,\n"
           "     *        N,K,M; d_dY lda=N, d_X ldb=K, d_dW ldc=N)\n"
           "     * dB stays on the shared column-reduction kernel; any cuBLAS\n"
           "     * failure falls back to the naive kernel for that output only. */\n"
           "    int useCublasBwd = ensureCublas() && cublasF64Enabled();\n"
           "    int dxDone = 0, dwDone = 0;\n"
           "    if (useCublasBwd) {\n"
           "        const double alpha = 1.0, beta = 1.0; /* += like the naive kernels */\n"
           "        cublasStatus_t st1 = CUBLAS_STATUS_SUCCESS;\n"
           "        cublasStatus_t st2 = CUBLAS_STATUS_SUCCESS;\n"
           "        if (dX != NULL && d_W != NULL && d_dY != NULL) {\n"
           "            st1 = p_cublasDgemm(g_cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,\n"
           "                                K, M, N, &alpha, d_W, N, d_dY, N, &beta, d_dX, K);\n"
           "        }\n"
           "        if (st1 == CUBLAS_STATUS_SUCCESS && dW != NULL && d_X != NULL && d_dY != NULL) {\n"
           "            st2 = p_cublasDgemm(g_cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,\n"
           "                                N, K, M, &alpha, d_dY, N, d_X, K, &beta, d_dW, N);\n"
           "        }\n"
           "        g_cublas_last = (int)(st1 != CUBLAS_STATUS_SUCCESS ? st1 : st2);\n"
           "        dxDone = (st1 == CUBLAS_STATUS_SUCCESS);\n"
           "        dwDone = (st2 == CUBLAS_STATUS_SUCCESS);\n"
           "    }\n"
           "\n"
           "    // 1. dX = dY @ W^T (naive fallback when the cuBLAS route did not run)\n"
           "    if (!dxDone && dX != NULL && d_W != NULL && d_dY != NULL) {\n"
           "        dim3 blocks_dx((K + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);\n"
           "        linear_bwd_dx_f64_kernel<<<blocks_dx, threads>>>(d_dY, d_W, d_dX, M, K, N);\n"
           "    }\n"
           "\n"
           "    // 2. dW = X^T @ dY (naive fallback when the cuBLAS route did not run)\n"
           "    if (!dwDone && dW != NULL && d_X != NULL && d_dY != NULL) {\n"
           "        dim3 blocks_dw((N + threads.x - 1) / threads.x, (K + threads.y - 1) / threads.y);\n"
           "        linear_bwd_dw_f64_kernel<<<blocks_dw, threads>>>(d_X, d_dY, d_dW, M, K, N);\n"
           "    }\n"
           "\n"
           "    // 3. dB = sum(dY, dim=0)  (shared column reduction, both routes)\n"
           "    if (has_bias && dB != NULL && d_dY != NULL) {\n"
           "        int threads_db = 256;\n"
           "        int blocks_db = (N + threads_db - 1) / threads_db;\n"
           "        linear_bwd_db_f64_kernel<<<blocks_db, threads_db>>>(d_dY, d_dB, M, N);\n"
           "    }\n"
           "\n"
           "    cudaDeviceSynchronize();\n")
    text = sub_once(text, old, new, "H-bwd-dispatch")

    # ---- Edit I: introspection comment --------------------------------------
    old = ("/* 1 = the f64 linear-forward GEMM will route through cublasDgemm\n"
           " * (requires cuBLAS present AND RUDY_CUBLAS_F64=1; default is the naive\n"
           " * kernel per the P2-2 perf finding). */")
    new = ("/* 1 = the f64 linear forward AND backward GEMMs will route through\n"
           " * cublasDgemm (requires cuBLAS present AND RUDY_CUBLAS_F64=1; default\n"
           " * is the naive kernels per the P2-2 perf finding). */")
    text = sub_once(text, old, new, "I-introspection")

    save_text(REMOTE, text, crlf)
    print("[ok] P2-2b patch applied: backward gemms routed (opt-in) with per-output fallback")


if __name__ == "__main__":
    main()
