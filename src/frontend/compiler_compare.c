#include "rudy/frontend/compiler_internal.h"

static bool isComparisonToken(TokenType type) {
    return type == TOKEN_LESS ||
           type == TOKEN_LESS_EQUAL ||
           type == TOKEN_GREATER ||
           type == TOKEN_GREATER_EQUAL ||
           type == TOKEN_EQUAL_EQUAL ||
           type == TOKEN_BANG_EQUAL ||
           type == TOKEN_IS ||
           type == TOKEN_IS_NOT ||
           type == TOKEN_IN ||
           type == TOKEN_NOT_IN;
}

static void emitComparisonOp(TokenType type) {
    switch (type) {
        case TOKEN_LESS: {
            Chunk* chunk = currentChunk();
            if (chunk->count >= 2 && chunk->code[chunk->count - 2] == OP_CONSTANT) {
                uint8_t cIdx = chunk->code[chunk->count - 1];
                Value cVal = chunk->constants.values[cIdx];
                if (IS_INT(cVal) && cVal.as.integer == 2) {
                    chunk->count -= 2;
                    emitByte(OP_LESS_INT_2);
                    return;
                }
            }
            emitByte(OP_LESS);
            break;
        }
        case TOKEN_LESS_EQUAL: {
            Chunk* chunk = currentChunk();
            if (chunk->count >= 2 && chunk->code[chunk->count - 2] == OP_CONSTANT) {
                uint8_t cIdx = chunk->code[chunk->count - 1];
                Value cVal = chunk->constants.values[cIdx];
                if (IS_INT(cVal) && cVal.as.integer == 1) {
                    chunk->count -= 2;
                    emitByte(OP_LESS_INT_2);
                    return;
                }
            }
            emitByte(OP_LESS_EQUAL);
            break;
        }
        case TOKEN_GREATER:       emitByte(OP_GREATER); break;
        case TOKEN_GREATER_EQUAL: emitByte(OP_GREATER_EQUAL); break;
        case TOKEN_EQUAL_EQUAL:   emitByte(OP_EQUAL); break;
        case TOKEN_BANG_EQUAL:    emitByte(OP_NOT_EQUAL); break;
        case TOKEN_IS:            emitByte(OP_EQUAL); break;
        case TOKEN_IS_NOT:        emitByte(OP_NOT_EQUAL); break;
        case TOKEN_IN:            emitByte(OP_IN); break;
        case TOKEN_NOT_IN:        emitBytes(OP_IN, OP_NOT); break;
        default: break;
    }
}

void comparison(bool canAssign) {
    (void)canAssign;
    TokenType firstOp = parser.previous.type;

    // Parse the right operand with higher precedence than comparison
    parsePrecedence(PREC_COMPARISON + 1);

    // If next token is not a comparison operator, this is a standard binary comparison
    if (!isComparisonToken(parser.current.type)) {
        emitComparisonOp(firstOp);
        return;
    }

    // --- Chained Comparison (e.g. 0 <= tok < len(out)) ---
    // Stack currently has [..., A, B]
    int falseJumps[16];
    int falseJumpCount = 0;

    // Duplicate middle operand B below A: [..., A, B] -> [..., B, A, B]
    emitByte(OP_DUP_UNDER);
    emitComparisonOp(firstOp);
    falseJumps[falseJumpCount++] = emitJump(OP_JUMP_IF_FALSE);
    emitByte(OP_POP); // discard True if comparison succeeded, leaving [..., B]

    while (isComparisonToken(parser.current.type)) {
        advance();
        TokenType nextOp = parser.previous.type;
        parsePrecedence(PREC_COMPARISON + 1);

        if (isComparisonToken(parser.current.type)) {
            emitByte(OP_DUP_UNDER);
            emitComparisonOp(nextOp);
            if (falseJumpCount < 16) {
                falseJumps[falseJumpCount++] = emitJump(OP_JUMP_IF_FALSE);
            }
            emitByte(OP_POP);
        } else {
            emitComparisonOp(nextOp);
            break;
        }
    }

    int exitJump = emitJump(OP_JUMP);

    // Short-circuit landing pad for all false jumps:
    // Stack has [..., B, False]
    for (int i = 0; i < falseJumpCount; i++) {
        patchJump(falseJumps[i]);
    }
    emitByte(OP_SWAP);
    emitByte(OP_POP); // discard B, leaving False on top

    patchJump(exitJump);
}
