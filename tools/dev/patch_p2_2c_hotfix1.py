#!/usr/bin/env python3
"""P2-2c hotfix 1: relocate residency helpers after full ObjTensor
definition and export cudaAutogradResidentPin1 (used cross-file)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARK_START = "/* ---- P2-2c residency pin helpers"
MARK_END = "/* ---- end P2-2c residency helpers ---------------------------------------------*/"


def load_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def save_text(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main() -> int:
    p = os.path.join(ROOT, "src", "ai", "cuda_autograd.c")
    t = load_text(p)
    if MARK_START not in t:
        print("E: helper block not found")
        return 1
    i = t.index(MARK_START)
    # block was inserted directly before cudaAutogradMemset -> cut up to it
    j = t.index("bool cudaAutogradMemset(void* dptr", i)
    block = t[i:j]
    # strip the block from its current (too-early) position
    t = t[:i] + t[j:].lstrip("\n")
    # make Pin1 externally visible
    block = block.replace("static void cudaAutogradResidentPin1(",
                          "void cudaAutogradResidentPin1(")
    # re-insert right before the MirrorBackwardOutput DEFINITION (ObjTensor
    # is fully defined by then; the forward decl above only needs pointers)
    anchor = "static void cudaAutogradMirrorBackwardOutput(ObjTensor* t, const double* dstUsed) {"
    if t.count(anchor) != 1:
        print(f"E: definition anchor {t.count(anchor)}x (expected 1)")
        return 1
    t = t.replace(anchor, block + "\n" + anchor)
    save_text(p, t)
    print("+ cuda_autograd.c: helpers relocated below ObjTensor definition; Pin1 exported")

    p = os.path.join(ROOT, "include", "rudy", "ai", "cuda_autograd.h")
    t = load_text(p)
    if "cudaAutogradResidentPin1" in t:
        print("= cuda_autograd.h: Pin1 already declared")
    else:
        t = t.replace("void cudaAutogradResidentPin2(",
                      "void cudaAutogradResidentPin1(ObjTensor* t);\nvoid cudaAutogradResidentPin2(", 1)
        save_text(p, t)
        print("+ cuda_autograd.h: Pin1 declared")
    return 0


if __name__ == "__main__":
    sys.exit(main())
