#include "rudy/runtime/jit_opt.h"
#include "rudy/core/opcode.h"
#include "rudy/core/value.h"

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

        /* P1-7: skip fused concat chains (2 operand bytes follow). */
        if (op == OP_CONCAT_LOCAL) { i += 3; continue; }  /* op + slot + count = 3 bytes */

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

        // Constant folding: OP_CONSTANT c1, OP_CONSTANT c2, OP_ADD/SUB/MUL/DIV/EQUAL/LESS/GREATER
        if (op == OP_CONSTANT && (i + 4 < count)) {
            if (code[i + 2] == OP_CONSTANT) {
                uint8_t c1Idx = code[i + 1];
                uint8_t c2Idx = code[i + 3];
                uint8_t binOp = code[i + 4];
                if (c1Idx < chunk->constants.count && c2Idx < chunk->constants.count) {
                    Value v1 = chunk->constants.values[c1Idx];
                    Value v2 = chunk->constants.values[c2Idx];
                    bool canFold = false;
                    Value foldedVal = NONE_VAL;

                    if (IS_INT(v1) && IS_INT(v2)) {
                        int64_t a = AS_INT(v1);
                        int64_t b = AS_INT(v2);
                        if (binOp == OP_ADD) {
                            foldedVal = INT_VAL(a + b);
                            canFold = true;
                        } else if (binOp == OP_SUBTRACT) {
                            foldedVal = INT_VAL(a - b);
                            canFold = true;
                        } else if (binOp == OP_MULTIPLY) {
                            foldedVal = INT_VAL(a * b);
                            canFold = true;
                        } else if (binOp == OP_DIVIDE && b != 0) {
                            foldedVal = (a % b == 0) ? INT_VAL(a / b) : FLOAT_VAL((double)a / (double)b);
                            canFold = true;
                        } else if (binOp == OP_EQUAL) {
                            foldedVal = BOOL_VAL(a == b);
                            canFold = true;
                        } else if (binOp == OP_GREATER) {
                            foldedVal = BOOL_VAL(a > b);
                            canFold = true;
                        } else if (binOp == OP_LESS) {
                            foldedVal = BOOL_VAL(a < b);
                            canFold = true;
                        }
                    } else if (IS_NUMBER(v1) && IS_NUMBER(v2)) {
                        double a = AS_NUMBER(v1);
                        double b = AS_NUMBER(v2);
                        if (binOp == OP_ADD) {
                            foldedVal = FLOAT_VAL(a + b);
                            canFold = true;
                        } else if (binOp == OP_SUBTRACT) {
                            foldedVal = FLOAT_VAL(a - b);
                            canFold = true;
                        } else if (binOp == OP_MULTIPLY) {
                            foldedVal = FLOAT_VAL(a * b);
                            canFold = true;
                        } else if (binOp == OP_DIVIDE && b != 0.0) {
                            foldedVal = FLOAT_VAL(a / b);
                            canFold = true;
                        } else if (binOp == OP_EQUAL) {
                            foldedVal = BOOL_VAL(a == b);
                            canFold = true;
                        } else if (binOp == OP_GREATER) {
                            foldedVal = BOOL_VAL(a > b);
                            canFold = true;
                        } else if (binOp == OP_LESS) {
                            foldedVal = BOOL_VAL(a < b);
                            canFold = true;
                        }
                    }

                    if (canFold) {
                        int newConst = addConstant(chunk, foldedVal);
                        if (newConst <= UINT8_MAX) {
                            code[i] = OP_CONSTANT;
                            code[i + 1] = (uint8_t)newConst;
                            code[i + 2] = (uint8_t)OP_NOP;
                            code[i + 3] = (uint8_t)OP_NOP;
                            code[i + 4] = (uint8_t)OP_NOP;
                            g_jitOptStats.constantsFolded++;
                            i += 4;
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
