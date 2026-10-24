#!/usr/bin/env python3
"""P2-1 diag: track last cublasSgemm status + expose via rudy_cuda_cublas_diag()."""
import os

REMOTE = os.path.join(ROOT, "src", "cuda", "rudy_cuda.cu")


def load_text(path):
    data = open(path, "rb").read()
    return data.decode("utf-8"), b"\r\n" in data


def save_text(path, text, crlf):
    data = text.replace("\r\n", "\n")
    if crlf:
        data = data.replace("\n", "\r\n")
    tmp = path + ".tmp_d"
    with open(tmp, "wb") as f:
        f.write(data.encode("utf-8"))
    os.replace(tmp, path)


def sub_once(text, old, new, tag):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"[{tag}] anchor count={n} (need 1)")
    return text.replace(old, new)


text, crlf = load_text(REMOTE)

# 1. add last-status tracker next to the handle statics
old = "static fn_cublasCreate_v2 p_cublasCreate_v2 = NULL;\nstatic fn_cublasSgemm      p_cublasSgemm    = NULL;\n"
new = old + "static int g_cublas_last = 0; /* last cublasSgemm status (diag) */\n"
text = sub_once(text, old, new, "tracker")

# 2. record status in the dispatch
old = ("        if (p_cublasSgemm(g_cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,\n"
       "                          N, M, K, &alpha, d_B, N, d_A, K, &beta, d_C, N)\n"
       "                == CUBLAS_STATUS_SUCCESS) {\n"
       "            gemmDone = 1;\n"
       "        }\n")
new = ("        cublasStatus_t st = p_cublasSgemm(g_cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,\n"
       "                                          N, M, K, &alpha, d_B, N, d_A, K, &beta, d_C, N);\n"
       "        g_cublas_last = (int)st;\n"
       "        if (st == CUBLAS_STATUS_SUCCESS) {\n"
       "            gemmDone = 1;\n"
       "        }\n")
text = sub_once(text, old, new, "dispatch-status")

# 3. diag export next to availability
old = ("RUDY_CUDA_EXPORT int rudy_cuda_cublas_available(void) {\n"
       "    return ensureCublas();\n"
       "}\n")
new = (old + "\n"
       "/* Diagnostics: low 16 bits = last cublasSgemm status (0 = success once\n"
       " * attempted), bits 16+ = loader tri-state (1 ready / -1 unavailable). */\n"
       "RUDY_CUDA_EXPORT int rudy_cuda_cublas_diag(void) {\n"
       "    return (g_cublas_last & 0xFFFF) | (g_cublas_state << 16);\n"
       "}\n")
text = sub_once(text, old, new, "diag-export")

save_text(REMOTE, text, crlf)
print("[ok] diag patch applied")
