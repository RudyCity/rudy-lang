#!/usr/bin/env python3
"""P2-1: cuBLAS dynamic-load backend for rudy_cuda_matmul_f32 (Grand Plan 5.1).

Edits src/cuda/rudy_cuda.cu:
  A. includes: windows.h + cublas_v2.h (types only) + stdlib.h under _WIN32
  B. cuBLAS loader section: tri-state lazy init, probe order mirrors the
     rudy_cuda.dll discovery convention, RUDY_NO_CUBLAS kill-switch
  C. new export rudy_cuda_cublas_available() inside the extern "C" block
  D. rudy_cuda_matmul_f32 dispatch: cublasSgemm via the row-major identity
     C_col(N,M) = B_col(N,K) x A_col(K,M), naive kernel kept as fallback

Idempotent (marker check), CRLF/LF tolerant, atomic (temp + replace).
"""
import os, sys

REMOTE = os.path.join(ROOT, "src", "cuda", "rudy_cuda.cu")
MARKER = "P2-1 cuBLAS dynamic-load backend"


def load_text(path):
    data = open(path, "rb").read()
    crlf = b"\r\n" in data
    return data.decode("utf-8"), crlf


def save_text(path, text, crlf):
    data = text.replace("\r\n", "\n")
    if crlf:
        data = data.replace("\n", "\r\n")
    tmp = path + ".tmp_p21"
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
        print("[skip] P2-1 already applied (marker present)")
        return

    # ---- Edit A: includes -------------------------------------------------
    old = "#include <math.h>\n"
    new = ("#include <math.h>\n#include <stdlib.h>\n"
           "#if defined(_WIN32)\n"
           "#include <windows.h>\n"
           "#include <cublas_v2.h> /* types only; functions resolved at runtime */\n"
           "#endif\n")
    text = sub_once(text, old, new, "A-includes")

    # ---- Edit B: loader section after the export-macro guard --------------
    old = ("#ifdef _WIN32\n"
           "#define RUDY_CUDA_EXPORT __declspec(dllexport)\n"
           "#else\n"
           "#define RUDY_CUDA_EXPORT\n"
           "#endif\n")
    new = old + """
// ------------------------------------------------------------------------------
// P2-1 cuBLAS dynamic-load backend
// ------------------------------------------------------------------------------
// Policy (grand-plan risk item R3): NEVER statically link cuBLAS. The library
// is probed at first GEMM; when present we route float GEMM through
// cublasSgemm, when absent the naive kernel below stays as the documented
// fallback so toolkit-less machines still work. RUDY_NO_CUBLAS=1 in the
// environment forces the naive path (A/B benchmarking kill-switch).

#if defined(_WIN32)
static HMODULE g_cublas_dll = NULL;
static cublasHandle_t g_cublas_handle = NULL;
/* tri-state: 0 = not probed yet, 1 = ready, -1 = unavailable / kill-switched */
static int g_cublas_state = 0;

typedef cublasStatus_t (*fn_cublasCreate_v2)(cublasHandle_t*);
typedef cublasStatus_t (*fn_cublasSgemm)(cublasHandle_t, cublasOperation_t,
                                         cublasOperation_t, int, int, int,
                                         const float*, const float*, int,
                                         const float*, int, const float*,
                                         float*, int);
static fn_cublasCreate_v2 p_cublasCreate_v2 = NULL;
static fn_cublasSgemm      p_cublasSgemm    = NULL;

static int ensureCublas(void) {
    if (g_cublas_state != 0) return (g_cublas_state > 0) ? 1 : 0;
    g_cublas_state = -1; /* pessimistic until proven otherwise */
    if (getenv("RUDY_NO_CUBLAS") != NULL) return 0;

    /* Probe order mirrors the rudy_cuda.dll discovery convention:
     * 1. bare name -> whatever is on PATH (toolkit bin, the staged copy in
     *    %LOCALAPPDATA%\\Programs\\rudy, ...) - covers most installs;
     * 2. explicit %CUDA_PATH%\\bin\\<name> - the Toolkit installer sets
     *    CUDA_PATH machine-wide even when its bin dir is not on PATH;
     * 3. the CUDA 11 name as a last resort for older installs. */
    const char* versions[] = { "cublas64_12.dll", "cublas64_11.dll" };
    char path[MAX_PATH];
    for (int v = 0; v < 2 && !g_cublas_dll; v++) {
        g_cublas_dll = LoadLibraryA(versions[v]);
        if (!g_cublas_dll) {
            const char* cudaPath = getenv("CUDA_PATH");
            if (cudaPath && strlen(cudaPath) < MAX_PATH - 32) {
                snprintf(path, sizeof(path), "%s\\bin\\%s", cudaPath, versions[v]);
                g_cublas_dll = LoadLibraryA(path);
            }
        }
    }
    if (!g_cublas_dll) return 0;

    p_cublasCreate_v2 = (fn_cublasCreate_v2)GetProcAddress(g_cublas_dll, "cublasCreate_v2");
    p_cublasSgemm     = (fn_cublasSgemm)GetProcAddress(g_cublas_dll, "cublasSgemm");
    if (!p_cublasCreate_v2 || !p_cublasSgemm) return 0;
    if (p_cublasCreate_v2(&g_cublas_handle) != CUBLAS_STATUS_SUCCESS) return 0;

    g_cublas_state = 1;
    return 1;
}
#else
/* Non-Windows builds of this DLL do not exist today (nvcc -shared is the only
 * build path); keep the stub so the .cu still compiles everywhere. */
static int ensureCublas(void) { return 0; }
#endif
"""
    text = sub_once(text, old, new, "B-loader")

    # ---- Edit C: availability export inside extern "C" ---------------------
    old = 'static char g_device_name[256] = "No CUDA Device";\n'
    new = (old + "\n"
           "/* Introspection for the harness / A/B scripts: 1 = cuBLAS GEMM will be\n"
           " * used by rudy_cuda_matmul_f32, 0 = naive kernel path. Probes lazily. */\n"
           "RUDY_CUDA_EXPORT int rudy_cuda_cublas_available(void) {\n"
           "    return ensureCublas();\n"
           "}\n")
    text = sub_once(text, old, new, "C-export")

    # ---- Edit D: dispatch inside rudy_cuda_matmul_f32 ----------------------
    old = ("    matmul_f32_kernel<<<blocks, threads>>>(d_A, d_B, d_C, M, N, K);\n"
           "    cudaDeviceSynchronize();\n")
    new = ("    /* ---- GEMM dispatch (P2-1) ------------------------------------------\n"
           "     * Rudy tensors are ROW-MAJOR: A[M,K] ld K, B[K,N] ld N, C[M,N] ld N.\n"
           "     * cuBLAS is COLUMN-MAJOR. Instead of ever transposing data, use the\n"
           "     * classic identity: a row-major MxK buffer viewed as column-major is\n"
           "     * its own transpose (KxM). Hence\n"
           "     *         C_row = A_row x B_row\n"
           "     * is exactly\n"
           "     *         C_col(NxM) = B_col(NxK) x A_col(KxM)\n"
           "     * - a single NON-transposed gemm with m=N, n=M, k=K, the B buffer as\n"
           "     * the first operand (lda = N), the A buffer as the second (ldb = K),\n"
           "     * and C written with ldc = N. No extra buffers, no copies; this\n"
           "     * adapter comment is the only place layout is handled. */\n"
           "    int gemmDone = 0;\n"
           "    if (ensureCublas()) {\n"
           "        const float alpha = 1.0f, beta = 0.0f;\n"
           "        if (p_cublasSgemm(g_cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,\n"
           "                          N, M, K, &alpha, d_B, N, d_A, K, &beta, d_C, N)\n"
           "                == CUBLAS_STATUS_SUCCESS) {\n"
           "            gemmDone = 1;\n"
           "        }\n"
           "        /* any cuBLAS failure falls through to the naive kernel below */\n"
           "    }\n"
           "    if (!gemmDone) {\n"
           "        matmul_f32_kernel<<<blocks, threads>>>(d_A, d_B, d_C, M, N, K);\n"
           "    }\n"
           "    cudaDeviceSynchronize();\n")
    text = sub_once(text, old, new, "D-dispatch")

    save_text(REMOTE, text, crlf)
    print("[ok] P2-1 patch applied: includes + loader + export + dispatch")


if __name__ == "__main__":
    main()
