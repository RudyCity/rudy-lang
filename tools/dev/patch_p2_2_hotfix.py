#!/usr/bin/env python3
"""P2-2 hotfix: escape-sequence bug in the cuBLAS CUDA_PATH fallback path.

"%s\\bin\\%s" in C contains \\b (backspace) + \\% (invalid) -> the fallback
LoadLibraryA path built from %CUDA_PATH% is corrupt on machines where
cublas64_12.dll is NOT on PATH. One-line fix: proper double backslashes.
Idempotent, CRLF-tolerant, atomic.
"""
import os

REMOTE = os.path.join(ROOT, "src", "cuda", "rudy_cuda.cu")
MARKER = '"%s\\\\bin\\\\%s"'


def load_text(path):
    data = open(path, "rb").read()
    crlf = b"\r\n" in data
    return data.decode("utf-8"), crlf


def save_text(path, text, crlf):
    data = text.replace("\r\n", "\n")
    if crlf:
        data = data.replace("\n", "\r\n")
    tmp = path + ".tmp_p22h"
    with open(tmp, "wb") as f:
        f.write(data.encode("utf-8"))
    os.replace(tmp, path)


def main():
    text, crlf = load_text(REMOTE)
    bad = '"%s\\bin\\%s"'          # source-level: %s \b in \ %s  (corrupt)
    good = '"%s\\\\bin\\\\%s"'     # source-level: %s \\bin\\ %s (correct)
    n = text.count(bad)
    if n == 0:
        if good in text:
            print("[skip] hotfix already applied")
            return
        raise SystemExit("[err] anchor not found")
    if n != 1:
        raise SystemExit(f"[err] anchor count={n} (need 1)")
    text = text.replace(bad, good)
    save_text(REMOTE, text, crlf)
    print("[ok] CUDA_PATH fallback path fixed")


if __name__ == "__main__":
    main()
