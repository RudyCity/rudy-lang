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
                /* The tail two bytes are only a *presumed* OP_CONSTANT pair;
                 * bounds-check the operand before indexing the constant pool. */
                if (cIdx < chunk->constants.count) {
                    Value cVal = cIdx < chunk->constants.count ? chunk->constants.values[cIdx] : NONE_VAL;
                    if (IS_INT(cVal) && cVal.as.integer == 2) {
                        chunk->count -= 2;
                        emitByte(OP_LESS_INT_2);
                        return;
                    }
                }
            }
            emitByte(OP_LESS);
            break;
        }
        case TOKEN_LESS_EQUAL: {
            Chunk* chunk = currentChunk();
            if (chunk->count >= 2 && chunk->code[chunk->count - 2] == OP_CONSTANT) {
                uint8_t cIdx = chunk->code[chunk->count - 1];
                if (cIdx < chunk->constants.count) {
                    Value cVal = cIdx < chunk->constants.count ? chunk->constants.values[cIdx] : NONE_VAL;
                    if (IS_INT(cVal) && cVal.as.integer == 1) {
                        chunk->count -= 2;
                        emitByte(OP_LESS_INT_2);
                        return;
                    }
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

static bool tryFoldComparison(TokenType op, Chunk* chunk, int lhsStartOffset, int rhsStartOffset) {
    int rhsEndOffset = chunk->count;
    Value rVal; int rLen = 0;
    if (!inspectConstant(chunk, rhsEndOffset, &rVal, &rLen)) return false;
    if (rLen != (rhsEndOffset - rhsStartOffset)) return false;

    Value lVal; int lLen = 0;
    if (!inspectConstant(chunk, rhsStartOffset, &lVal, &lLen)) return false;
    if (lLen != (rhsStartOffset - lhsStartOffset)) return false;

    bool result = false;
    bool canFold = false;

    if (IS_NUMBER(lVal) && IS_NUMBER(rVal)) {
        double l = AS_NUMBER(lVal);
        double r = AS_NUMBER(rVal);
        switch (op) {
            case TOKEN_LESS:          result = (l < r);  canFold = true; break;
            case TOKEN_LESS_EQUAL:    result = (l <= r); canFold = true; break;
            case TOKEN_GREATER:       result = (l > r);  canFold = true; break;
            case TOKEN_GREATER_EQUAL: result = (l >= r); canFold = true; break;
            case TOKEN_EQUAL_EQUAL:
            case TOKEN_IS:            result = (l == r); canFold = true; break;
            case TOKEN_BANG_EQUAL:
            case TOKEN_IS_NOT:        result = (l != r); canFold = true; break;
            default: break;
        }
    } else {
        switch (op) {
            case TOKEN_EQUAL_EQUAL:
            case TOKEN_IS:            result = valuesEqual(lVal, rVal);  canFold = true; break;
            case TOKEN_BANG_EQUAL:
            case TOKEN_IS_NOT:        result = !valuesEqual(lVal, rVal); canFold = true; break;
            default: break;
        }
    }

    if (canFold) {
        chunk->count -= (lLen + rLen);
        emitByte(result ? OP_TRUE : OP_FALSE);
        return true;
    }
    return false;
}

void comparison(bool canAssign) {
    (void)canAssign;
    TokenType firstOp = parser.previous.type;
    int lhsStartOffset = current->exprStartChunkOffset;
    int rhsStartOffset = currentChunk()->count;

    // Parse the right operand with higher precedence than comparison
    parsePrecedence(PREC_COMPARISON + 1);

    // If next token is not a comparison operator, this is a standard binary comparison
    if (!isComparisonToken(parser.current.type)) {
        if (tryFoldComparison(firstOp, currentChunk(), lhsStartOffset, rhsStartOffset)) {
            current->lastCmpOffset = -1;
            return;
        }
        emitComparisonOp(firstOp);
        current->lastCmpOffset = currentChunk()->count - 1;
        return;
    }

    // --- Chained Comparison (e.g. 0 <= tok < len(out)) ---
    // Stack currently has [..., A, B]
    current->lastCmpOffset = -1; /* landing pads follow; nothing fusable */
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
