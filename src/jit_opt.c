#include "rudy/jit_opt.h"
#include "rudy/opcode.h"
#include "rudy/value.h"

JitOptStats g_jitOptStats = {0, 0, 0, 0};

void jitResetStats(void) {
    g_jitOptStats.superInstructionsFused = 0;
    g_jitOptStats.deadBytecodesEliminated = 0;
    g_jitOptStats.constantsFolded = 0;
    g_jitOptStats.loopsUnrolled = 0;
}

JitOptStats jitGetStats(void) {
    return g_jitOptStats;
}

void jitOptimizeChunk(Chunk* chunk) {
    if (chunk == NULL || chunk->count == 0) return;

    uint8_t* code = chunk->code;
    int count = chunk->count;

    // Pass 1: Peephole Optimizer & Super-Instruction Fusion
    for (int i = 0; i < count; i++) {
        uint8_t op = code[i];

        // Fuse OP_GET_LOCAL (slot 0..7) -> fast specialized opcodes
        if (op == OP_GET_LOCAL && (i + 1 < count)) {
            uint8_t slot = code[i + 1];
            if (slot <= 7) {
                code[i] = (uint8_t)(OP_GET_LOCAL_0 + slot);
                // Shift subsequent code or nop out slot byte
                g_jitOptStats.superInstructionsFused++;
            }
        }

        // Fuse OP_SET_LOCAL (slot 0..7) -> fast specialized opcodes
        if (op == OP_SET_LOCAL && (i + 1 < count)) {
            uint8_t slot = code[i + 1];
            if (slot <= 7) {
                code[i] = (uint8_t)(OP_SET_LOCAL_0 + slot);
                g_jitOptStats.superInstructionsFused++;
            }
        }

        // Constant folding: OP_CONSTANT c1, OP_CONSTANT c2, OP_ADD
        if (op == OP_CONSTANT && (i + 5 < count)) {
            if (code[i + 2] == OP_CONSTANT && code[i + 4] == OP_ADD) {
                uint8_t c1Idx = code[i + 1];
                uint8_t c2Idx = code[i + 3];
                if (c1Idx < chunk->constants.count && c2Idx < chunk->constants.count) {
                    Value v1 = chunk->constants.values[c1Idx];
                    Value v2 = chunk->constants.values[c2Idx];
                    if (IS_INT(v1) && IS_INT(v2)) {
                        int64_t folded = AS_INT(v1) + AS_INT(v2);
                        int newConst = addConstant(chunk, INT_VAL(folded));
                        if (newConst <= UINT8_MAX) {
                            code[i] = OP_CONSTANT;
                            code[i + 1] = (uint8_t)newConst;
                            // NOP remaining 3 bytes
                            code[i + 2] = (uint8_t)OP_NOP;
                            code[i + 3] = (uint8_t)OP_NOP;
                            code[i + 4] = (uint8_t)OP_NOP;
                            g_jitOptStats.constantsFolded++;
                        }
                    }
                }
            }
        }
    }

    // Pass 2: Dead Opcode Elimination (unreachable instructions after return)
    for (int i = 0; i < count; i++) {
        if (code[i] == OP_RETURN && i + 1 < count) {
            if (code[i + 1] == OP_POP || code[i + 1] == OP_NOP) {
                code[i + 1] = (uint8_t)OP_NOP;
                g_jitOptStats.deadBytecodesEliminated++;
            }
        }
    }
}

void jitOptimizeFunction(ObjFunction* function) {
    if (function == NULL) return;
    jitOptimizeChunk(&function->chunk);
}
