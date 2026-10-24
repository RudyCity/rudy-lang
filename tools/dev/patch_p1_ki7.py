#!/usr/bin/env python3
"""patch_p1_ki7.py - KI-7 sweep: coherent host mirrors across every CUDA
backward/optimizer output and forward destination in src/ai/cuda_autograd.c.

KI-1 (cudaLinearForward) and KI-1b (cudaLinearBackward) fixed two members of
one bug family: the .cu kernels write either the tensor's GPU buffer or a
host buffer, and the wrappers (a) never refreshed t->data for GPU-written
outputs and (b) unconditionally claimed `onGpu = true` even for host-written
outputs. tensorGetDataOrDequant() short-circuits on t->data != NULL, so CPU
consumers (sum/print/item/indexing) silently read stale or zero data.

This patch extends the already-landed helper cudaAutogradMirrorBackwardOutput()
to every remaining site in this file:
  - backward/optimizer outputs: replace the forced `x->onGpu = true` claims
    with mirror refreshes (a host-written output no longer lies about onGpu)
  - forward destinations: refresh the host mirror after a successful kernel
    (same contract the KI-1 fix gave cudaLinearForward)

No kernel changes, no dispatch changes, no semantic change beyond host/GPU
coherence. Idempotent: skips any site already patched.
Line-ending tolerant (CRLF / LF).
See benchmarks/KNOWN-ISSUES.md (KI-7).
"""
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parents[2] / "src" / "ai" / "cuda_autograd.c"

DECL = """\
/* KI-7 sweep: generic kernel-output mirror, declared here because
   cudaTranspose precedes the helper definition below (KI-1/KI-1b family).
   See benchmarks/KNOWN-ISSUES.md (KI-7). */
static void cudaAutogradMirrorBackwardOutput(ObjTensor* t, const double* dstUsed);

"""

# (old, new, label) - each `old` must be unique in the file.
EDITS = [
    # --- forward declaration (cudaTranspose is defined before the helper) ---
    ("bool cudaTranspose(ObjTensor* in, ObjTensor* out) {",
     DECL + "bool cudaTranspose(ObjTensor* in, ObjTensor* out) {",
     "fwd-decl"),

    # --- Class B: forward destinations (mirror refresh, KI-1 contract) ---
    ("""    int ok = g_cudaTranspose(pIn, pOut, rows, cols);
    if (!ok) return false;
    out->onGpu = true;""",
     """    int ok = g_cudaTranspose(pIn, pOut, rows, cols);
    if (!ok) return false;
    /* KI-7: refresh the host mirror for the GPU-written destination. */
    cudaAutogradMirrorBackwardOutput(out, pOut);
    out->onGpu = true;""",
     "transpose-fwd"),

    ("""    int ok = g_cudaRMSNormFwd(pX, pG, pY, batches, D, eps);
    if (!ok) return false;

    out->onGpu = true;""",
     """    int ok = g_cudaRMSNormFwd(pX, pG, pY, batches, D, eps);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pY);
    out->onGpu = true;""",
     "rmsnorm-fwd"),

    ("""    int ok = g_cudaEmbeddingFwd(pW, pIdx, pY, num_indices, D, V);
    if (!ok) return false;

    out->onGpu = true;""",
     """    int ok = g_cudaEmbeddingFwd(pW, pIdx, pY, num_indices, D, V);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pY);
    out->onGpu = true;""",
     "embedding-fwd"),

    ("""    int ok = g_cudaLayerNormFwd(pX, pG, pB, pY, batches, D, eps, has_beta);
    if (!ok) return false;

    out->onGpu = true;""",
     """    int ok = g_cudaLayerNormFwd(pX, pG, pB, pY, batches, D, eps, has_beta);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pY);
    out->onGpu = true;""",
     "layernorm-fwd"),

    ("""    int ok = g_cudaActivationFwd(pX, pY, N, act_type);
    if (!ok) return false;

    out->onGpu = true;""",
     """    int ok = g_cudaActivationFwd(pX, pY, N, act_type);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pY);
    out->onGpu = true;""",
     "activation-fwd"),

    ("""    int ok = g_cudaRoPEFwd(pX, pC, pS, pY, batches, seq_len, num_heads, head_dim);
    if (!ok) return false;

    out->onGpu = true;""",
     """    int ok = g_cudaRoPEFwd(pX, pC, pS, pY, batches, seq_len, num_heads, head_dim);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pY);
    out->onGpu = true;""",
     "rope-fwd"),

    ("""    int ok = g_cudaSDPAFwd(pQ, pK, pV, pM, pO, batches, Sq, Sk, D, Dv, scale, is_causal ? 1 : 0);
    if (!ok) return false;

    out->onGpu = true;""",
     """    int ok = g_cudaSDPAFwd(pQ, pK, pV, pM, pO, batches, Sq, Sk, D, Dv, scale, is_causal ? 1 : 0);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pO);
    out->onGpu = true;""",
     "sdpa-fwd"),

    ("""    int ok = g_cudaHuberLossFwd(pP, pT, pL, N, delta);
    if (!ok) return false;

    loss->onGpu = true;""",
     """    int ok = g_cudaHuberLossFwd(pP, pT, pL, N, delta);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(loss, pL);
    loss->onGpu = true;""",
     "huber-fwd"),

    ("""    int ok = g_cudaElemMathFwd(pIn, pOut, N, op_code, scalar_param);
    if (!ok) return false;

    out->onGpu = true;""",
     """    int ok = g_cudaElemMathFwd(pIn, pOut, N, op_code, scalar_param);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pOut);
    out->onGpu = true;""",
     "elemmath-fwd"),

    ("""    int ok = g_cudaElemBinaryFwd(pA, pB, pC, N, op_code);
    if (!ok) return false;

    out->onGpu = true;""",
     """    int ok = g_cudaElemBinaryFwd(pA, pB, pC, N, op_code);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pC);
    out->onGpu = true;""",
     "elembinary-fwd"),

    # --- Class A: backward/optimizer outputs (mirror refresh replaces
    #     unconditional onGpu claims; host-written outputs stop lying) ---
    ("""    if (dx) dx->onGpu = true;
    if (dgamma) dgamma->onGpu = true;
    return true;
}""",
     """    /* KI-7: mirror refresh replaces the unconditional onGpu claims. */
    cudaAutogradMirrorBackwardOutput(dx, pdX);
    cudaAutogradMirrorBackwardOutput(dgamma, pdG);
    return true;
}""",
     "rmsnorm-bwd"),

    ("""    int ok = g_cudaEmbeddingBwd(pdY, pIdx, pdW, num_indices, D, V);
    if (!ok) return false;

    dw->onGpu = true;
    return true;
}""",
     """    int ok = g_cudaEmbeddingBwd(pdY, pIdx, pdW, num_indices, D, V);
    if (!ok) return false;

    /* KI-7: mirror refresh replaces the unconditional onGpu claim. */
    cudaAutogradMirrorBackwardOutput(dw, pdW);
    return true;
}""",
     "embedding-bwd"),

    ("""    p->onGpu = true;
    m->onGpu = true;
    v->onGpu = true;
    return true;
}""",
     """    /* KI-7: optimizer state written by the kernel must refresh its host
       mirror (a stale p mirror makes checkpoint/save and any CPU-side read
       observe pre-step values); host-written state no longer claims onGpu. */
    cudaAutogradMirrorBackwardOutput(p, pdP);
    cudaAutogradMirrorBackwardOutput(m, pdM);
    cudaAutogradMirrorBackwardOutput(v, pdV);
    return true;
}""",
     "adamw-step"),

    ("""    if (dx) dx->onGpu = true;
    if (dgamma) dgamma->onGpu = true;
    if (dbeta) dbeta->onGpu = true;
    return true;
}""",
     """    /* KI-7: mirror refresh replaces the unconditional onGpu claims. */
    cudaAutogradMirrorBackwardOutput(dx, pdX);
    cudaAutogradMirrorBackwardOutput(dgamma, pdG);
    cudaAutogradMirrorBackwardOutput(dbeta, pdB);
    return true;
}""",
     "layernorm-bwd"),

    ("""    int ok = g_cudaActivationBwd(pX, pdY, pdX, N, act_type);
    if (!ok) return false;

    dx->onGpu = true;
    return true;
}""",
     """    int ok = g_cudaActivationBwd(pX, pdY, pdX, N, act_type);
    if (!ok) return false;

    /* KI-7: mirror refresh replaces the unconditional onGpu claim. */
    cudaAutogradMirrorBackwardOutput(dx, pdX);
    return true;
}""",
     "activation-bwd"),

    ("""    int ok = g_cudaCrossEntropyBwd(pX, pT, pG, pdX, B, C);
    if (!ok) return false;

    dx->onGpu = true;
    return true;
}""",
     """    int ok = g_cudaCrossEntropyBwd(pX, pT, pG, pdX, B, C);
    if (!ok) return false;

    /* KI-7: mirror refresh replaces the unconditional onGpu claim. */
    cudaAutogradMirrorBackwardOutput(dx, pdX);
    return true;
}""",
     "crossentropy-bwd"),

    ("""    p->onGpu = true;
    if (has_v && v) v->onGpu = true;
    return true;
}""",
     """    /* KI-7: optimizer state mirror refresh (same contract as AdamW). */
    cudaAutogradMirrorBackwardOutput(p, pdP);
    cudaAutogradMirrorBackwardOutput(v, pdV);
    return true;
}""",
     "sgd-step"),

    ("""    int ok = g_cudaHuberLossBwd(pP, pT, pG, pdX, N, delta);
    if (!ok) return false;

    dx->onGpu = true;
    return true;
}""",
     """    int ok = g_cudaHuberLossBwd(pP, pT, pG, pdX, N, delta);
    if (!ok) return false;

    /* KI-7: mirror refresh replaces the unconditional onGpu claim. */
    cudaAutogradMirrorBackwardOutput(dx, pdX);
    return true;
}""",
     "huber-bwd"),

    # --- helper doc comment: note the widened scope ---
    ("""   KI-1 forward fix; see benchmarks/KNOWN-ISSUES.md (KI-1b). */""",
     """   KI-1 forward fix; since the KI-7 sweep every backward/optimizer output
   and every forward destination in this file routes through this helper.
   See benchmarks/KNOWN-ISSUES.md (KI-1b, KI-7). */""",
     "helper-comment"),
]


def apply(text, old, new):
    """Returns (text, status). CRLF/LF tolerant, idempotent."""
    if new in text:
        return text, "skip"
    if old in text:
        return text.replace(old, new, 1), "ok"
    crlf = "\r\n" in text
    if crlf:
        o2 = old.replace("\n", "\r\n")
        n2 = new.replace("\n", "\r\n")
        if o2 in text:
            return text.replace(o2, n2, 1), "ok-crlf"
        tn = text.replace("\r\n", "\n")
        if old in tn:
            return tn.replace(old, new, 1).replace("\n", "\r\n"), "ok-norm"
    else:
        tn = text.replace("\r\n", "\n")
        if old in tn:
            return tn.replace(old, new, 1), "ok-norm"
    return text, "MISS"


def main():
    if not TARGET.exists():
        print(f"KI7: target not found: {TARGET}")
        return 2
    text = TARGET.read_text(encoding="utf-8", errors="replace")
    statuses = {}
    for old, new, label in EDITS:
        text, st = apply(text, old, new)
        statuses[label] = st
    missing = [k for k, v in statuses.items() if v == "MISS"]
    for label, st in statuses.items():
        print(f"  {label:18s} {st}")
    if missing:
        print(f"KI7: FAILED - {len(missing)} site(s) not matched: {missing}")
        return 1
    TARGET.write_text(text, encoding="utf-8", newline="")
    applied = sum(1 for v in statuses.values() if v.startswith("ok"))
    print(f"KI7: OK - {applied} edit(s) applied, "
          f"{statuses.get('fwd-decl')} decl, rest skipped/ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
