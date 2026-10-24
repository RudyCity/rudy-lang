#!/usr/bin/env python3
"""patch_p1_ki1b.py - KI-1b fix: cudaLinearBackward host-mirror refresh.

Grand Plan P1 follow-up to the KI-1 forward fix. cudaLinearBackward wrote
gradients into the tensor's GPU buffer but never refreshed the host mirror
(t->data), and unconditionally claimed onGpu=true even when the kernel
destination was actually the host buffer. tensorGetDataOrDequant()
short-circuits on t->data != NULL, so any read after a grad-accumulating
backward returned stale values.

Fix: a static helper mirrors the KI-1 forward fix - refresh the host mirror
when the GPU buffer was the destination - and the forced onGpu claims are
dropped for host-written outputs.

Idempotent: skips if the helper is already present.
Line-ending tolerant (CRLF / LF).
"""
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parents[2] / "src" / "ai" / "cuda_autograd.c"

HELPER = """\
/* KI-1b fix (Grand Plan P1 follow-up): keep backward outputs coherent.
   The .cu backward wrapper writes either the tensor's GPU buffer (when it
   has one) or stages a device temp and copies back into t->data (host
   destination). Only in the first case can t->data go stale, and only in
   the second case may onGpu stay false: tensorGetDataOrDequant()
   short-circuits on t->data != NULL, so an unrefreshed mirror silently
   feeds CPU consumers old values after grad accumulation. Mirror of the
   KI-1 forward fix; see benchmarks/KNOWN-ISSUES.md (KI-1b). */
static void cudaAutogradMirrorBackwardOutput(ObjTensor* t, const double* dstUsed) {
    if (t == NULL || dstUsed == NULL) return;
    if (!(t->onGpu && t->gpuPointer != NULL)) return;
    if (dstUsed != (const double*)t->gpuPointer) return;
    size_t outBytes = (size_t)t->totalElements * sizeof(double);
    if (outBytes == 0) return;
    if (t->data == NULL && t->totalElements > 0) {
        t->data = ALLOCATE(double, t->totalElements);
    }
    if (t->data != NULL) {
        cudaAutogradMemcpyD2H(t->data, t->gpuPointer, outBytes);
    }
}

"""

OLD_TAIL = """\
    if (dx) dx->onGpu = true;
    if (dw) dw->onGpu = true;
    if (db) db->onGpu = true;
    return true;
}
"""

NEW_TAIL = """\
    /* KI-1b fix: refresh host mirrors for GPU-written outputs instead of
       unconditionally claiming onGpu (a host-written output has no valid
       device copy behind it and must not be flagged onGpu).
       See benchmarks/KNOWN-ISSUES.md (KI-1b). */
    cudaAutogradMirrorBackwardOutput(dx, pdX);
    cudaAutogradMirrorBackwardOutput(dw, pdW);
    cudaAutogradMirrorBackwardOutput(db, pdB);
    return true;
}
"""

HELPER_ANCHOR = "bool cudaLinearBackward(ObjTensor* x, ObjTensor* w, ObjTensor* dy,"


def main() -> int:
    if not TARGET.exists():
        print(f"[ki1b] FAIL: target not found: {TARGET}")
        return 2

    raw = TARGET.read_bytes()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8")

    if "cudaAutogradMirrorBackwardOutput" in text:
        print("[ki1b] SKIP: helper already present (idempotent)")
        return 0

    nl = "\r\n" if crlf else "\n"
    old_tail = OLD_TAIL.replace("\n", nl)
    new_tail = NEW_TAIL.replace("\n", nl)
    helper = HELPER.replace("\n", nl)
    anchor = HELPER_ANCHOR

    if old_tail not in text:
        print("[ki1b] FAIL: cudaLinearBackward tail anchor not found "
              "(file changed upstream?)")
        return 2
    if anchor not in text:
        print("[ki1b] FAIL: cudaLinearBackward definition anchor not found")
        return 2
    if text.count(old_tail) != 1:
        print(f"[ki1b] FAIL: tail anchor matched {text.count(old_tail)} times, need 1")
        return 2

    text = text.replace(old_tail, new_tail)
    text = text.replace(anchor, helper + anchor, 1)

    TARGET.write_bytes(text.encode("utf-8"))
    print(f"[ki1b] OK: patched {TARGET.name} "
          f"(line endings: {'CRLF' if crlf else 'LF'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
