#!/usr/bin/env python3
"""Task 23 docs: KI-19 FIXED entries, repro update, README residency/budget
entry, GRAND_PLAN 5.8 dedup. Idempotent, CRLF-safe, self-verifying."""
import sys


def find(content, text):
    if text in content:
        return text
    crlf = text.replace("\n", "\r\n")
    if crlf in content:
        return crlf
    return None


def replace_one(path, content, old, new, label):
    hit = find(content, old)
    if hit is None:
        if find(content, new) is not None:
            print("  already  %s" % label)
            return content, True
        print("  MISS     %s" % label)
        return content, False
    if "\r\n" in hit:
        replacement = new.replace("\n", "\r\n")
    else:
        replacement = new
    if content.count(hit) != 1:
        print("  AMBIG(x%d) %s" % (content.count(hit), label))
        return content, False
    print("  applied  %s" % label)
    return content.replace(hit, replacement, 1), True


def main():
    ok = True

    # ---- benchmarks/KNOWN-ISSUES.md ----
    p = "benchmarks/KNOWN-ISSUES.md"
    c = open(p, "rb").read().decode("utf-8")
    c, r = replace_one(p, c,
        "### KI-19 — functions assigned to class attributes don't get the method-calling convention (NEW, OPEN, feed P2-1)",
        "### KI-19 — functions assigned to class attributes don't get the method-calling convention — FIXED (P2-2f)",
        "KI-19 header")
    ok = ok and r
    c, r = replace_one(p, c,
        "- Python: `B.m = m2; b.m()` -> 2. Repro: `benchmarks/repro_ki19.rdy`\n"
        "  (expected to exit 70 until fixed — the file documents the bug, the last\n"
        "  line is the failing call).",
        "- Python: `B.m = m2; b.m()` -> 2. Repro: `benchmarks/repro_ki19.rdy`\n"
        "  (FIXED in P2-2f: the script now runs to completion and prints\n"
        "  `ki19_result = PASS`; it still exits 70 on builds older than the fix).",
        "KI-19 repro note")
    ok = ok and r
    c, r = replace_one(p, c,
        "- Fix direction (P2-1): bind the receiver as the self argument for callables\n"
        "  reached through instance GET/INVOKE whose function arity expects it\n"
        "  (descriptor-style adaptation), or normalize the arity convention at method\n"
        "  definition time. Either way, add the parity case to the P1-5 grammar.",
        "- Fix (P2-2f): `ObjFunction` gained an `includesSelf` flag (false only for\n"
        "  TYPE_METHOD/TYPE_INITIALIZER, so class-body methods are untouched).\n"
        "  Every dispatch site that reaches a plain function through an instance —\n"
        "  the bound-method case of `callValue`, `invoke()` field scan / MIC / MRO,\n"
        "  `invokeFromClass`, MIC dispatch, the varargs path, and\n"
        "  `vmInvokeCallable` — pushes the receiver one extra time so it becomes\n"
        "  the formal self parameter (`argCount + 1`; slots[0] stays the callee\n"
        "  slot). Instance-attribute GET stays unbound (Python parity). Known\n"
        "  limit: keyword-calling a plain function through an instance\n"
        "  (`b.m(x=1)`) is not yet adapted (kw path untouched).",
        "KI-19 fix note")
    ok = ok and r
    open(p, "wb").write(c.encode("utf-8"))

    # ---- benchmarks/repro_ki19.rdy ----
    p = "benchmarks/repro_ki19.rdy"
    c = open(p, "rb").read().decode("utf-8")
    c, r = replace_one(p, c,
        "# EXPECTED while KI-19 is OPEN: exit 70, \"Expected at least 1 arguments but got 0\"\n"
        "# on the last line (the bound call of an arity-1 function receives no self).",
        "# FIXED (P2-2f): the script now runs to completion; the final line prints\n"
        "# ki19_result = PASS (the bound call receives self automatically).",
        "repro comment")
    ok = ok and r
    marker = 'print("ki19_result = PASS")\n'
    if marker not in c and marker.replace("\n", "\r\n") not in c:
        if not c.endswith("\n"):
            c += "\n"
        c += "\n" + marker
        print("  applied  repro PASS marker")
    else:
        print("  already  repro PASS marker")
    open(p, "wb").write(c.encode("utf-8"))

    # ---- README.md ----
    p = "README.md"
    c = open(p, "rb").read().decode("utf-8")
    entry = (
        "### 0. GPU Residency Persistence, VRAM Budget & Explicit-Self Methods (P2-2c..P2-2f)\n"
        "- **GPU residency (`RUDY_CUDA_RESIDENT=1`)**: host tensors auto-pin to\n"
        "  persistent device mirrors on first CUDA-op contact (semantics identical\n"
        "  to explicit `.cuda()`), removing per-call cudaMalloc+H2D staging — 4.3x\n"
        "  on small/medium training loops (RTX 3070 Ti).\n"
        "- **VRAM budget (`RUDY_CUDA_RESIDENT_BUDGET`)**: safe LRU eviction with\n"
        "  host-mirror refresh before free. **Default when unset = 25% of total\n"
        "  VRAM (min 256 MB)**; set `0` explicitly for unlimited; builds older\n"
        "  than the default keep unlimited behavior. Auto-pin covers\n"
        "  SDPA/FA2-delegation/Embedding plus a device-resident RoPE table cache.\n"
        "- **Device elementwise & FA2 crash fixes (KI-21/KI-22)**: element-wise\n"
        "  math and `F.flash_attention_2` on tensors after `.to(\"cuda\")` no\n"
        "  longer dereference freed host buffers — full device paths with\n"
        "  materialization fallbacks.\n"
        "- **Explicit-self methods (KI-19)**: plain functions stored as class\n"
        "  attributes now receive the receiver as `self` when reached through an\n"
        "  instance (`B.m = fn; b.m()`, `f = b.m; f()`), matching Python's\n"
        "  descriptor binding; instance-attribute GET stays unbound like Python.\n"
        "\n"
    )
    c, r = replace_one(p, c,
        "---\nRudy v7.251.0 achieves complete parity",
        "---\n" + entry + "Rudy v7.251.0 achieves complete parity",
        "README residency entry")
    ok = ok and r
    open(p, "wb").write(c.encode("utf-8"))

    # ---- GRAND_PLAN.md dedup 5.8 ----
    p = "GRAND_PLAN.md"
    c = open(p, "rb").read().decode("utf-8")
    h = "### 5.8 P2-2c/P2-2d/P2-2e — GPU residency persistence (delivered early)"
    i1 = c.find(h)
    i2 = c.find(h, i1 + 1) if i1 != -1 else -1
    if i1 != -1 and i2 != -1:
        c = c[:i1] + c[i2:]
        print("  applied  GRAND_PLAN 5.8 dedup (removed first duplicate)")
    elif i1 != -1:
        print("  already  GRAND_PLAN 5.8 single copy")
    else:
        print("  MISS     GRAND_PLAN 5.8 heading not found")
        ok = False
    open(p, "wb").write(c.encode("utf-8"))

    if not ok:
        print("SOME EDITS FAILED")
        sys.exit(1)
    print("DOCS ALL OK")


main()
