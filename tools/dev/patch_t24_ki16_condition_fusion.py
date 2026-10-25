#!/usr/bin/env python3
"""T24 / KI-16 root fix: emitConditionJump() fused a comparison by sniffing
the LAST BYTE of the chunk. When an if-condition folds to a constant
(e.g. `not (32 >= 31)` -> [OP_CONSTANT <False>]) and the constant's POOL
INDEX numerically equals a comparison opcode (45 == OP_EQUAL), the fusion
rewrote the INDEX byte into OP_JUMP_IF_NOT_EQUAL + 0xff 0xff, corrupting
the instruction stream: the branch lost its condition, dead code executed
at runtime (leaking its temporaries, +2 stack), and every later local slot
shifted - the next for-in read garbage slots ("no method 'len'", SEGV,
hangs). Fix: track the offset of the genuinely-emitted comparison
(current->lastCmpOffset, set only right after emitComparisonOp) and fuse
only when it still is the last byte. Idempotent; aborts on mismatch."""
import io, sys

def patch(path, edits):
    with io.open(path, "r", encoding="utf-8", newline="") as f:
        src = f.read()
    crlf = "\r\n" in src
    def adapt(t):
        return t.replace("\n", "\r\n") if crlf else t
    changed = 0
    for old, new in edits:
        old, new = adapt(old), adapt(new)
        if new in src:
            print(f"[skip] {path}: already applied")
            continue
        n = src.count(old)
        if n != 1:
            print(f"ABORT: {path}: anchor x{n}: {old[:70]!r}")
            sys.exit(1)
        src = src.replace(old, new)
        changed += 1
    if changed:
        with io.open(path, "w", encoding="utf-8", newline="") as f:
            f.write(src)
    print(f"[ok] {path}: {changed} edit(s) (crlf={crlf})")

# 1. Compiler struct field
patch("include/rudy/frontend/compiler_internal.h", [(
    "    int exprStartChunkOffset;\n} Compiler;",
    "    int exprStartChunkOffset;\n"
    "    /* KI-16: chunk offset of the comparison opcode emitted by the\n"
    "     * current condition expression, or -1. emitConditionJump() may\n"
    "     * fuse it into a fused jump only while it is still the last\n"
    "     * byte; a stale or folded-away comparison must never fuse. */\n"
    "    int lastCmpOffset;\n"
    "} Compiler;",
)])

# 2. init
patch("src/frontend/compiler_core.c", [(
    "    compiler->exprStartChunkOffset = 0;\n",
    "    compiler->exprStartChunkOffset = 0;\n"
    "    compiler->lastCmpOffset = -1;\n",
)])

# 3. comparison(): record offset after raw emit; clear on fold / chained path
patch("src/frontend/compiler_compare.c", [
    (
        "        if (tryFoldComparison(firstOp, currentChunk(), lhsStartOffset, rhsStartOffset)) {\n"
        "            return;\n"
        "        }\n"
        "        emitComparisonOp(firstOp);\n"
        "        return;\n"
        "    }\n",
        "        if (tryFoldComparison(firstOp, currentChunk(), lhsStartOffset, rhsStartOffset)) {\n"
        "            current->lastCmpOffset = -1;\n"
        "            return;\n"
        "        }\n"
        "        emitComparisonOp(firstOp);\n"
        "        current->lastCmpOffset = currentChunk()->count - 1;\n"
        "        return;\n"
        "    }\n",
    ),
    (
        "    // --- Chained Comparison (e.g. 0 <= tok < len(out)) ---\n"
        "    // Stack currently has [..., A, B]\n"
        "    int falseJumps[16];\n",
        "    // --- Chained Comparison (e.g. 0 <= tok < len(out)) ---\n"
        "    // Stack currently has [..., A, B]\n"
        "    current->lastCmpOffset = -1; /* landing pads follow; nothing fusable */\n"
        "    int falseJumps[16];\n",
    ),
])

# 4. emitConditionJump(): offset guard
patch("src/frontend/compiler_stmt.c", [(
    "static int emitConditionJump(void) {\n"
    "    if (!current->hasLogicalOp && currentChunk()->count > 0) {\n",
    "static int emitConditionJump(void) {\n"
    "    /* KI-16: fuse the trailing comparison only while the comparison\n"
    "     * opcode emitted by THIS condition is still the last byte. A bare\n"
    "     * last-byte sniff misreads a folded constant's pool index (e.g.\n"
    "     * False at slot 45 == OP_EQUAL) as an opcode and corrupts the\n"
    "     * stream: the branch loses its condition, dead code executes, and\n"
    "     * every later local slot shifts (\"no method 'len'\", SEGV, hang). */\n"
    "    if (current->lastCmpOffset != currentChunk()->count - 1) {\n"
    "        return emitJump(OP_POP_JUMP_IF_FALSE);\n"
    "    }\n"
    "    current->lastCmpOffset = -1;\n"
    "    if (!current->hasLogicalOp && currentChunk()->count > 0) {\n",
)])
print("KI-16 root fix applied")
