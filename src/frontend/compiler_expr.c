#include "rudy/frontend/compiler_internal.h"
#include "rudy/core/bigint.h"
#include <math.h>
#include <string.h>

/* Task 42: arrow-sugar lowerers (defined near lambdaExpression). */
static void arrowLambdaParens(void);
static void arrowLambdaSingle(void);

static bool tryFoldBinary(TokenType op, Chunk* chunk, int lhsStartOffset, int rhsStartOffset) {
    int rhsEndOffset = chunk->count;
    Value rVal; int rLen = 0;
    if (!inspectConstant(chunk, rhsEndOffset, &rVal, &rLen)) return false;
    if (rLen != (rhsEndOffset - rhsStartOffset)) return false;

    Value lVal; int lLen = 0;
    if (!inspectConstant(chunk, rhsStartOffset, &lVal, &lLen)) return false;
    if (lLen != (rhsStartOffset - lhsStartOffset)) return false;

    Value folded = NONE_VAL;
    bool canFold = false;

    if (IS_INT(lVal) && IS_INT(rVal)) {
        int64_t l = AS_INT(lVal);
        int64_t r = AS_INT(rVal);
        switch (op) {
            case TOKEN_PLUS: {
                int64_t res;
                if (!addInt64Overflow(l, r, &res)) { folded = INT_VAL(res); canFold = true; }
                break;
            }
            case TOKEN_MINUS: {
                int64_t res;
                if (!subInt64Overflow(l, r, &res)) { folded = INT_VAL(res); canFold = true; }
                break;
            }
            case TOKEN_STAR: {
                int64_t res;
                if (!mulInt64Overflow(l, r, &res)) { folded = INT_VAL(res); canFold = true; }
                break;
            }
            case TOKEN_SLASH:
                if (r != 0) { folded = FLOAT_VAL((double)l / (double)r); canFold = true; }
                break;
            case TOKEN_SLASH_SLASH:
                /* KI-15: Python `//` floors toward negative infinity; C `/`
                 * truncates toward zero. Guard INT64_MIN / -1 (C UB). */
                if (r != 0 && !(l == INT64_MIN && r == -1)) {
                    int64_t q = l / r;
                    if ((l % r) != 0 && ((l < 0) != (r < 0))) q -= 1;
                    folded = INT_VAL(q); canFold = true;
                }
                break;
            case TOKEN_PERCENT:
                /* KI-15: Python `%` takes the sign of the divisor; C `%`
                 * takes the sign of the dividend. Guard INT64_MIN % -1 (UB). */
                if (r != 0 && !(l == INT64_MIN && r == -1)) {
                    int64_t m = l % r;
                    if (m != 0 && ((m < 0) != (r < 0))) m += r;
                    folded = INT_VAL(m); canFold = true;
                }
                break;
            case TOKEN_STAR_STAR:
                if (r >= 0) {
                    if (l == 0 && r == 0) { folded = INT_VAL(1); canFold = true; }
                    else if (l == 1 || r == 0) { folded = INT_VAL(1); canFold = true; }
                    else if (l == -1) { folded = INT_VAL((r % 2 == 0) ? 1 : -1); canFold = true; }
                    else if (l == 0) { folded = INT_VAL(0); canFold = true; }
                    else if (r > 0) {
                        int64_t res = 1;
                        int64_t b = l;
                        int64_t e = r;
                        bool overflow = false;
                        while (e > 0) {
                            if (e & 1) {
                                if (mulInt64Overflow(res, b, &res)) { overflow = true; break; }
                            }
                            e >>= 1;
                            if (e > 0) {
                                if (mulInt64Overflow(b, b, &b)) { overflow = true; break; }
                            }
                        }
                        if (!overflow) {
                            folded = INT_VAL(res);
                            canFold = true;
                        }
                    }
                } else if (l != 0) {
                    folded = FLOAT_VAL(pow((double)l, (double)r));
                    canFold = true;
                }
                break;
            case TOKEN_AMP:         folded = INT_VAL(l & r); canFold = true; break;
            case TOKEN_PIPE:        folded = INT_VAL(l | r); canFold = true; break;
            case TOKEN_CARET:       folded = INT_VAL(l ^ r); canFold = true; break;
            case TOKEN_LEFT_SHIFT:
                if (r == 0) { folded = INT_VAL(l); canFold = true; }
                else if (l == 0 && r >= 0) { folded = INT_VAL(0); canFold = true; }
                else if (r > 0 && r < 63) {
                    if (l > 0 && l <= (INT64_MAX >> r)) {
                        folded = INT_VAL((int64_t)((uint64_t)l << r));
                        canFold = true;
                    } else if (l < 0 && l >= (INT64_MIN >> r)) {
                        folded = INT_VAL((int64_t)((uint64_t)l << r));
                        canFold = true;
                    }
                }
                break;
            case TOKEN_RIGHT_SHIFT:
                if (r >= 0 && r < 64) { folded = INT_VAL(l >> r); canFold = true; }
                break;
            default: break;
        }
    } else if (IS_NUMBER(lVal) && IS_NUMBER(rVal)) {
        double l = AS_NUMBER(lVal);
        double r = AS_NUMBER(rVal);
        switch (op) {
            case TOKEN_PLUS:        folded = FLOAT_VAL(l + r); canFold = true; break;
            case TOKEN_MINUS:       folded = FLOAT_VAL(l - r); canFold = true; break;
            case TOKEN_STAR:        folded = FLOAT_VAL(l * r); canFold = true; break;
            case TOKEN_SLASH:
                if (r != 0.0) { folded = FLOAT_VAL(l / r); canFold = true; }
                break;
            case TOKEN_SLASH_SLASH:
                if (r != 0.0) { folded = FLOAT_VAL(floor(l / r)); canFold = true; }
                break;
            case TOKEN_PERCENT:
                if (r != 0.0) { folded = FLOAT_VAL(fmod(l, r)); canFold = true; }
                break;
            case TOKEN_STAR_STAR:   folded = FLOAT_VAL(pow(l, r)); canFold = true; break;
            default: break;
        }
    } else if (IS_STRING(lVal) && IS_STRING(rVal) && op == TOKEN_PLUS) {
        ObjString* ls = AS_STRING(lVal);
        ObjString* rs = AS_STRING(rVal);
        int len = ls->length + rs->length;
        char* buf = ALLOCATE(char, len + 1);
        memcpy(buf, objStringChars(ls), ls->length);
        memcpy(buf + ls->length, objStringChars(rs), rs->length);
        buf[len] = '\0';
        folded = OBJ_VAL(takeString(buf, len));
        canFold = true;
    }

    if (canFold) {
        chunk->count -= (lLen + rLen);
        emitConstant(folded);
        return true;
    }
    return false;
}

void binary(bool canAssign) {
    (void)canAssign;
    TokenType operatorType = parser.previous.type;
    ParseRule* rule = getRule(operatorType);
    int lhsStartOffset = current->exprStartChunkOffset;
    int rhsStartOffset = currentChunk()->count;

    if (operatorType == TOKEN_STAR_STAR) {
        parsePrecedence((Precedence)(rule->precedence));
    } else {
        parsePrecedence((Precedence)(rule->precedence + 1));
    }

    if (tryFoldBinary(operatorType, currentChunk(), lhsStartOffset, rhsStartOffset)) {
        return;
    }

    switch (operatorType) {
        case TOKEN_PLUS: {
            Chunk* chunk = currentChunk();
            if (chunk->count >= 2 && chunk->code[chunk->count - 2] == OP_CONSTANT) {
                uint8_t cIdx = chunk->code[chunk->count - 1];
                Value cVal = cIdx < chunk->constants.count ? chunk->constants.values[cIdx] : NONE_VAL;
                if (IS_INT(cVal) && cVal.as.integer == 1) {
                    chunk->count -= 2;
                    emitByte(OP_ADD_INT_1);
                    break;
                }
            }
            emitByte(OP_ADD);
            break;
        }
        case TOKEN_MINUS: {
            Chunk* chunk = currentChunk();
            if (chunk->count >= 2 && chunk->code[chunk->count - 2] == OP_CONSTANT) {
                uint8_t cIdx = chunk->code[chunk->count - 1];
                Value cVal = cIdx < chunk->constants.count ? chunk->constants.values[cIdx] : NONE_VAL;
                if (IS_INT(cVal)) {
                    if (cVal.as.integer == 1) {
                        chunk->count -= 2;
                        emitByte(OP_SUB_INT_1);
                        break;
                    } else if (cVal.as.integer == 2) {
                        chunk->count -= 2;
                        emitByte(OP_SUB_INT_2);
                        break;
                    }
                }
            }
            emitByte(OP_SUBTRACT);
            break;
        }
        case TOKEN_STAR:          emitByte(OP_MULTIPLY); break;
        case TOKEN_SLASH:         emitByte(OP_DIVIDE); break;
        case TOKEN_SLASH_SLASH:   emitByte(OP_FLOOR_DIVIDE); break;
        case TOKEN_PERCENT:       emitByte(OP_MODULO); break;
        case TOKEN_STAR_STAR:     emitByte(OP_POWER); break;
        case TOKEN_AT:            emitByte(OP_MATMUL); break;
        case TOKEN_AMP:           emitByte(OP_BIT_AND); break;
        case TOKEN_PIPE:          emitByte(OP_BIT_OR); break;
        case TOKEN_CARET:         emitByte(OP_BIT_XOR); break;
        case TOKEN_LEFT_SHIFT:    emitByte(OP_SHIFT_LEFT); break;
        case TOKEN_RIGHT_SHIFT:   emitByte(OP_SHIFT_RIGHT); break;
        default: return;
    }
}

void call(bool canAssign) {
    (void)canAssign;
    bool hasVarargs = false;
    bool hasKwargs = false;
    uint8_t argCount = argumentList(&hasVarargs, &hasKwargs);
    if (hasKwargs) emitBytes(OP_CALL_KW, argCount);
    else if (hasVarargs) emitBytes(OP_CALL_VARARGS, argCount);
    else if (argCount <= 3) emitByte((uint8_t)(OP_CALL_0 + argCount));
    else emitBytes(OP_CALL, argCount);
}

static uint8_t matchAugmentedOp(void) {
    if (match(TOKEN_PLUS_EQUAL)) return OP_ADD;
    if (match(TOKEN_MINUS_EQUAL)) return OP_SUBTRACT;
    if (match(TOKEN_STAR_EQUAL)) return OP_MULTIPLY;
    if (match(TOKEN_SLASH_EQUAL)) return OP_DIVIDE;
    if (match(TOKEN_SLASH_SLASH_EQUAL)) return OP_FLOOR_DIVIDE;
    if (match(TOKEN_PERCENT_EQUAL)) return OP_MODULO;
    if (match(TOKEN_AMP_EQUAL)) return OP_BIT_AND;
    if (match(TOKEN_PIPE_EQUAL)) return OP_BIT_OR;
    if (match(TOKEN_CARET_EQUAL)) return OP_BIT_XOR;
    if (match(TOKEN_LEFT_SHIFT_EQUAL)) return OP_SHIFT_LEFT;
    if (match(TOKEN_RIGHT_SHIFT_EQUAL)) return OP_SHIFT_RIGHT;
    return 0;
}

void dot(bool canAssign) {
    if (parser.current.type == TOKEN_IDENTIFIER || (parser.current.type >= TOKEN_AND && parser.current.type <= TOKEN_YIELD)) {
        advance();
    } else {
        consume(TOKEN_IDENTIFIER, "Expected property or method name after '.'.");
    }
    int name = identifierConstant(&parser.previous);

    if (canAssign && match(TOKEN_EQUAL)) {
        expression();
        emitConstOp(OP_SET_PROPERTY, OP_SET_PROPERTY_16, name);
        return;
    }
    if (canAssign) {
        uint8_t augOp = matchAugmentedOp();
        if (augOp != 0) {
            emitByte(OP_DUP);
            emitConstOp(OP_GET_PROPERTY, OP_GET_PROPERTY_16, name);
            expression();
            emitByte(augOp);
            emitConstOp(OP_SET_PROPERTY, OP_SET_PROPERTY_16, name);
            return;
        }
    }
    if (match(TOKEN_LPAREN)) {
        bool hasVarargs = false;
        bool hasKwargs = false;
        uint8_t argCount = argumentList(&hasVarargs, &hasKwargs);
        if (hasKwargs) {
            emitConstOp(OP_INVOKE_KW, OP_INVOKE_KW_16, name);
            emitByte(argCount);
        } else if (hasVarargs) {
            emitConstOp(OP_INVOKE_VARARGS, OP_INVOKE_VARARGS_16, name);
            emitByte(argCount);
        } else {
            emitConstOp(OP_INVOKE, OP_INVOKE_16, name);
            emitByte(argCount);
        }
    } else {
        emitConstOp(OP_GET_PROPERTY, OP_GET_PROPERTY_16, name);
    }
}

void safeDot(bool canAssign) {
    (void)canAssign;
    if (current && current->strictPython) {
        error("Rudy operator '?.' is disabled in strict Python mode.");
        return;
    }
    if (parser.current.type == TOKEN_IDENTIFIER || (parser.current.type >= TOKEN_AND && parser.current.type <= TOKEN_YIELD)) {
        advance();
    } else {
        consume(TOKEN_IDENTIFIER, "Expected property name after '?.'.");
    }
    int name = identifierConstant(&parser.previous);
    emitBytes(OP_SAFE_GET_PROPERTY, (uint8_t)name);
}

void nullCoalesce(bool canAssign) {
    (void)canAssign;
    if (current && current->strictPython) {
        error("Rudy operator '?\?' is disabled in strict Python mode.");
        return;
    }
    emitByte(OP_DUP);
    emitByte(OP_NONE);
    emitByte(OP_EQUAL); // true if left is None
    int elseJump = emitJump(OP_JUMP_IF_FALSE); // if not None, jump to keep left
    emitByte(OP_POP); // pop true
    emitByte(OP_POP); // pop None
    parsePrecedence(PREC_OR);
    int endJump = emitJump(OP_JUMP);
    patchJump(elseJump);
    emitByte(OP_POP); // pop false
    patchJump(endJump);
}

/* Modern pipeline syntax: value |> fn, value |> fn(a, b), chained pipes.
 * The left-hand expression becomes the FIRST positional call argument.
 * Parse explicit right-hand arguments once, left-to-right, and avoid
 * interpreting fn(...) as an early call without the piped value. */
void pipeOp(bool canAssign) {
    (void)canAssign;
    if (current && current->strictPython) {
        error("Rudy operator '|>' is disabled in strict Python mode.");
        return;
    }
    consume(TOKEN_IDENTIFIER, "Expected function name after '|>'.");
    Token funcTok = parser.previous;
    namedVariable(funcTok, false);
    emitByte(OP_SWAP); /* [value, fn] -> [fn, value] */
    int argc = 1;
    if (match(TOKEN_LPAREN)) {
        if (!check(TOKEN_RPAREN)) {
            do {
                if (argc == 254) {
                    error("Too many pipeline function arguments.");
                    break;
                }
                expression();
                ++argc;
            } while (match(TOKEN_COMMA));
        }
        consume(TOKEN_RPAREN, "Expected ')' after pipeline function arguments.");
    }
    emitBytes(OP_CALL, (uint8_t)argc);
}

void subscript(bool canAssign) {
    bool isSlice = false;
    bool hasStep = false;

    if (match(TOKEN_COLON)) {
        isSlice = true;
        emitConstant(NONE_VAL); // start = None
        if (check(TOKEN_RBRACKET) || check(TOKEN_COLON)) {
            emitConstant(NONE_VAL); // stop = None
        } else {
            expression(); // stop
        }
        if (match(TOKEN_COLON)) {
            hasStep = true;
            if (check(TOKEN_RBRACKET)) {
                emitConstant(NONE_VAL); // step = None
            } else {
                expression(); // step
            }
        }
    } else {
        expression(); // start or single index
        if (match(TOKEN_COLON)) {
            isSlice = true;
            if (check(TOKEN_RBRACKET) || check(TOKEN_COLON)) {
                emitConstant(NONE_VAL); // stop = None
            } else {
                expression(); // stop
            }
            if (match(TOKEN_COLON)) {
                hasStep = true;
                if (check(TOKEN_RBRACKET)) {
                    emitConstant(NONE_VAL); // step = None
                } else {
                    expression(); // step
                }
            }
        } else if (match(TOKEN_COMMA)) {
            int count = 1;
            while (!check(TOKEN_RBRACKET) && !check(TOKEN_EOF)) {
                expression();
                count++;
                if (!match(TOKEN_COMMA)) break;
            }
            emitBytes(OP_BUILD_LIST, (uint8_t)count);
        }
    }

    consume(TOKEN_RBRACKET, "Expected ']' after index/slice.");

    if (isSlice) {
        if (!hasStep) {
            emitConstant(NONE_VAL); // default step = None
        }
        emitByte(OP_SLICE);
    } else if (canAssign && match(TOKEN_EQUAL)) {
        expression();
        emitByte(OP_SET_INDEX);
        current->lastOp = OP_SET_INDEX;
    } else {
        uint8_t augOp = canAssign ? matchAugmentedOp() : 0;
        if (augOp != 0) {
            emitByte(OP_DUP2);
            emitByte(OP_GET_INDEX);
            expression();
            emitByte(augOp);
            emitByte(OP_SET_INDEX);
            current->lastOp = OP_SET_INDEX;
            return;
        }
        emitByte(OP_GET_INDEX);
        current->lastOp = OP_GET_INDEX;
    }
}

void literal(bool canAssign) {
    (void)canAssign;
    switch (parser.previous.type) {
        case TOKEN_FALSE: emitByte(OP_FALSE); break;
        case TOKEN_NONE:  emitByte(OP_NONE); break;
        case TOKEN_TRUE:  emitByte(OP_TRUE); break;
        default: return;
    }
}

void grouping(bool canAssign) {
    (void)canAssign;
    /* Task 42: `(params) => expr` arrow sugar. Must run before the
     * empty-tuple branch so `() => expr` is not read as an empty
     * tuple. The probe validates the raw token shape without
     * touching parser or lexer state. */
    if (lexerProbeArrowParams(parser.previous.start)) {
        if (current && current->strictPython) {
            error("Rudy operator '=>' is disabled in strict Python mode.");
            return;
        }
        arrowLambdaParens();
        return;
    }
    if (check(TOKEN_RPAREN)) {
        advance();
        emitBytes(OP_BUILD_TUPLE, 0);
        return;
    }
    if (generatorExpressionAhead()) {
        generatorExpression();
        return;
    }
    expression();
    if (match(TOKEN_COMMA)) {
        int count = 1;
        while (!check(TOKEN_RPAREN) && !check(TOKEN_EOF)) {
            expression();
            count++;
            if (!match(TOKEN_COMMA)) break;
        }
        consume(TOKEN_RPAREN, "Expected ')' after tuple elements.");
        emitBytes(OP_BUILD_TUPLE, (uint8_t)count);
        return;
    }
    consume(TOKEN_RPAREN, "Expected ')' after expression.");
}

void number(bool canAssign) {
    (void)canAssign;
    if (parser.previous.type == TOKEN_INT) {
        int rawLen = parser.previous.length;
        const char* rawStart = parser.previous.start;
        bool hasBasePrefix = (rawLen >= 2 && rawStart[0] == '0' &&
                             (rawStart[1] == 'x' || rawStart[1] == 'X' ||
                              rawStart[1] == 'o' || rawStart[1] == 'O' ||
                              rawStart[1] == 'b' || rawStart[1] == 'B'));
        if (!hasBasePrefix && rawLen <= 18) {
            char buf[32];
            int j = 0;
            for (int i = 0; i < rawLen; i++) {
                char c = rawStart[i];
                if (c != '_') buf[j++] = c;
            }
            buf[j] = '\0';
            int64_t value = (int64_t)strtoll(buf, NULL, 10);
            emitConstant(INT_VAL(value));
            return;
        }

        ObjBigInt* bi = bigIntFromString(rawStart, rawLen, 0);
        if (bi != NULL) {
            emitConstant(bigIntToCanonicalValue(bi));
        } else {
            emitConstant(INT_VAL(0));
        }
    } else {
        char buf[128];
        int len = parser.previous.length;
        if (len >= (int)sizeof(buf)) len = (int)sizeof(buf) - 1;
        int j = 0;
        for (int i = 0; i < len; i++) {
            char c = parser.previous.start[i];
            if (c != '_') buf[j++] = c;
        }
        buf[j] = '\0';
        double value = strtod(buf, NULL);
        emitConstant(FLOAT_VAL(value));
    }
}

void imaginary(bool canAssign) {
    (void)canAssign;
    double value = strtod(parser.previous.start, NULL);
    emitConstant(OBJ_VAL(allocateComplex(0.0, value)));
}

/* Decode Python fixed-width Unicode escapes as UTF-8, allowing WTF-8
 * ONLY for explicitly escaped surrogate codepoints in strict Python.
 * The lexer still rejects malformed physical source input and bytes.decode
 * remains strict UTF-8. Each escape fits the source-sized string buffer. */
static bool appendUnicodeEscape(const char* content, int contentLen, int* cursor,
                                char* dest, int* outLen, int digits) {
    uint32_t cp = 0;
    if (*cursor + digits >= contentLen) {
        error("SyntaxError: truncated Unicode escape sequence");
        return false;
    }
    for (int j = 1; j <= digits; ++j) {
        unsigned char c = (unsigned char)content[*cursor + j];
        uint32_t hex = c >= '0' && c <= '9' ? (uint32_t)(c - '0') :
                       c >= 'a' && c <= 'f' ? (uint32_t)(c - 'a' + 10) :
                       c >= 'A' && c <= 'F' ? (uint32_t)(c - 'A' + 10) : 16u;
        if (hex == 16u) {
            error("SyntaxError: invalid hexadecimal digit in Unicode escape");
            return false;
        }
        cp = (cp << 4) | hex;
    }
    if (cp > 0x10ffffu ||
        ((cp >= 0xd800u && cp <= 0xdfffu) && !current->strictPython)) {
        error("SyntaxError: Unicode escape is not a valid UTF-8 scalar");
        return false;
    }
    *cursor += digits;
    if (cp <= 0x7fu) dest[(*outLen)++] = (char)cp;
    else if (cp <= 0x7ffu) {
        dest[(*outLen)++] = (char)(0xc0u | (cp >> 6));
        dest[(*outLen)++] = (char)(0x80u | (cp & 63u));
    } else if (cp <= 0xffffu) {
        dest[(*outLen)++] = (char)(0xe0u | (cp >> 12));
        dest[(*outLen)++] = (char)(0x80u | ((cp >> 6) & 63u));
        dest[(*outLen)++] = (char)(0x80u | (cp & 63u));
    } else {
        dest[(*outLen)++] = (char)(0xf0u | (cp >> 18));
        dest[(*outLen)++] = (char)(0x80u | ((cp >> 12) & 63u));
        dest[(*outLen)++] = (char)(0x80u | ((cp >> 6) & 63u));
        dest[(*outLen)++] = (char)(0x80u | (cp & 63u));
    }
    return true;
}

void string(bool canAssign) {
    (void)canAssign;
    const char* raw = parser.previous.start;
    int rawLen = parser.previous.length;

    bool isRaw = false;
    int offset = 0;
    if (rawLen >= 3 && ((raw[0] == 'r' || raw[0] == 'R') && (raw[1] == 'b' || raw[1] == 'B'))) {
        isRaw = true;
        offset = 2;
    } else if (rawLen >= 3 && ((raw[0] == 'b' || raw[0] == 'B') && (raw[1] == 'r' || raw[1] == 'R'))) {
        isRaw = true;
        offset = 2;
    } else if (rawLen >= 2 && (raw[0] == 'r' || raw[0] == 'R')) {
        isRaw = true;
        offset = 1;
    } else if (rawLen >= 2 && (raw[0] == 'b' || raw[0] == 'B')) {
        isRaw = false;
        offset = 1;
    }
    raw += offset;
    rawLen -= offset;

    int quoteLen = 1;
    if (rawLen >= 6 && (raw[0] == raw[1] && raw[1] == raw[2])) {
        quoteLen = 3;
    }

    const char* content = raw + quoteLen;
    int contentLen = rawLen - 2 * quoteLen;

    int bufferCap = contentLen + 1;
    char* buffer = ALLOCATE(char, bufferCap);
    int outLen = 0;

    for (int i = 0; i < contentLen; i++) {
        if (!isRaw && content[i] == '\\' && i + 1 < contentLen) {
            i++;
            switch (content[i]) {
                case 'n': buffer[outLen++] = '\n'; break;
                case 't': buffer[outLen++] = '\t'; break;
                case 'r': buffer[outLen++] = '\r'; break;
                case '\\': buffer[outLen++] = '\\'; break;
                case '\'': buffer[outLen++] = '\''; break;
                case '"': buffer[outLen++] = '\"'; break;
                case '0': buffer[outLen++] = '\0'; break;
                case 'a': buffer[outLen++] = '\a'; break;
                case 'b': buffer[outLen++] = '\b'; break;
                case 'f': buffer[outLen++] = '\f'; break;
                case 'v': buffer[outLen++] = '\v'; break;
                case 'u':
                case 'U': {
                    int digits = content[i] == 'u' ? 4 : 8;
                    if (!appendUnicodeEscape(content, contentLen, &i, buffer, &outLen, digits)) {
                        FREE_ARRAY(char, buffer, bufferCap);
                        return;
                    }
                    break;
                }
                case 'x': {
                    if (i + 2 < contentLen) {
                        char h1 = content[i + 1];
                        char h2 = content[i + 2];
                        int v1 = (h1 >= '0' && h1 <= '9') ? (h1 - '0') : ((h1 >= 'a' && h1 <= 'f') ? (h1 - 'a' + 10) : ((h1 >= 'A' && h1 <= 'F') ? (h1 - 'A' + 10) : -1));
                        int v2 = (h2 >= '0' && h2 <= '9') ? (h2 - '0') : ((h2 >= 'a' && h2 <= 'f') ? (h2 - 'a' + 10) : ((h2 >= 'A' && h2 <= 'F') ? (h2 - 'A' + 10) : -1));
                        if (v1 >= 0 && v2 >= 0) {
                            buffer[outLen++] = (char)((v1 << 4) | v2);
                            i += 2;
                            break;
                        }
                    }
                    buffer[outLen++] = '\\';
                    buffer[outLen++] = 'x';
                    break;
                }
                default:
                    buffer[outLen++] = '\\';
                    buffer[outLen++] = content[i];
                    break;
            }
        } else {
            buffer[outLen++] = content[i];
        }
    }
    buffer[outLen] = '\0';

    /* ----------------------------------------------------------------
     * Implicit / adjacent string literal concatenation (Python-style).
     * If the very next token (possibly on the next line inside parens)
     * is also a STRING token, consume it and append its decoded content
     * to the same buffer.  We keep looping until no more adjacent
     * string tokens are found.  This allows:
     *   x = ("Hello, "
     *         "world!")          # => "Hello, world!"
     *   LONG = ("first part "
     *            "second part "
     *            "third part")   # => one concatenated constant
     * ---------------------------------------------------------------- */
    while (check(TOKEN_STRING)) {
        advance();   /* consume the adjacent string token */
        const char* raw2    = parser.previous.start;
        int         rawLen2 = parser.previous.length;

        /* detect prefix (r, b, rb, br) */
        bool isRaw2  = false;
        int  offset2 = 0;
        if (rawLen2 >= 3 && ((raw2[0]=='r'||raw2[0]=='R') && (raw2[1]=='b'||raw2[1]=='B'))) { isRaw2=true;  offset2=2; }
        else if (rawLen2 >= 3 && ((raw2[0]=='b'||raw2[0]=='B') && (raw2[1]=='r'||raw2[1]=='R'))) { isRaw2=true;  offset2=2; }
        else if (rawLen2 >= 2 && (raw2[0]=='r'||raw2[0]=='R')) { isRaw2=true;  offset2=1; }
        else if (rawLen2 >= 2 && (raw2[0]=='b'||raw2[0]=='B')) { isRaw2=false; offset2=1; }
        raw2    += offset2;
        rawLen2 -= offset2;

        int quoteLen2 = 1;
        if (rawLen2 >= 6 && raw2[0]==raw2[1] && raw2[1]==raw2[2]) quoteLen2 = 3;

        const char* content2    = raw2 + quoteLen2;
        int         contentLen2 = rawLen2 - 2 * quoteLen2;
        if (contentLen2 < 0) contentLen2 = 0;

        /* grow buffer to fit appended content */
        char* newBuf = ALLOCATE(char, outLen + contentLen2 + 1);
        memcpy(newBuf, buffer, outLen);
        FREE_ARRAY(char, buffer, bufferCap);
        buffer = newBuf;
        bufferCap = outLen + contentLen2 + 1;

        /* decode and append the second string */
        for (int i2 = 0; i2 < contentLen2; i2++) {
            if (!isRaw2 && content2[i2] == '\\' && i2 + 1 < contentLen2) {
                i2++;
                switch (content2[i2]) {
                    case 'n':  buffer[outLen++] = '\n'; break;
                    case 't':  buffer[outLen++] = '\t'; break;
                    case 'r':  buffer[outLen++] = '\r'; break;
                    case '\\': buffer[outLen++] = '\\'; break;
                    case '\'': buffer[outLen++] = '\''; break;
                    case '"':  buffer[outLen++] = '"';  break;
                    case '0':  buffer[outLen++] = '\0'; break;
                    case 'a':  buffer[outLen++] = '\a'; break;
                    case 'b':  buffer[outLen++] = '\b'; break;
                    case 'f':  buffer[outLen++] = '\f'; break;
                    case 'v':  buffer[outLen++] = '\v'; break;
                    case 'u':
                    case 'U': {
                        int digits = content2[i2] == 'u' ? 4 : 8;
                        if (!appendUnicodeEscape(content2, contentLen2, &i2, buffer, &outLen, digits)) {
                            FREE_ARRAY(char, buffer, bufferCap);
                            return;
                        }
                        break;
                    }
                    case 'x': {
                        if (i2 + 2 < contentLen2) {
                            char hh1 = content2[i2+1], hh2 = content2[i2+2];
                            int vv1 = (hh1>='0'&&hh1<='9')?(hh1-'0'):((hh1>='a'&&hh1<='f')?(hh1-'a'+10):((hh1>='A'&&hh1<='F')?(hh1-'A'+10):-1));
                            int vv2 = (hh2>='0'&&hh2<='9')?(hh2-'0'):((hh2>='a'&&hh2<='f')?(hh2-'a'+10):((hh2>='A'&&hh2<='F')?(hh2-'A'+10):-1));
                            if (vv1>=0 && vv2>=0) { buffer[outLen++]=(char)((vv1<<4)|vv2); i2+=2; break; }
                        }
                        buffer[outLen++] = '\\';
                        buffer[outLen++] = 'x';
                        break;
                    }
                    default:
                        buffer[outLen++] = '\\';
                        buffer[outLen++] = content2[i2];
                        break;
                }
            } else {
                buffer[outLen++] = content2[i2];
            }
        }
        buffer[outLen] = '\0';
    }

    /* takeString owns a buffer of exactly outLen + 1 bytes; the decode
     * workspace may be larger after escape processing/concatenation. */
    char* exact = ALLOCATE(char, outLen + 1);
    memcpy(exact, buffer, (size_t)outLen + 1);
    FREE_ARRAY(char, buffer, bufferCap);
    emitConstant(OBJ_VAL(takeString(exact, outLen)));
}

void bytesLiteral(bool canAssign) {
    (void)canAssign;
    const char* raw = parser.previous.start;
    int rawLen = parser.previous.length;

    bool isRaw = false;
    int offset = 0;
    if (rawLen >= 3 && ((raw[0] == 'r' || raw[0] == 'R') && (raw[1] == 'b' || raw[1] == 'B'))) {
        isRaw = true;
        offset = 2;
    } else if (rawLen >= 3 && ((raw[0] == 'b' || raw[0] == 'B') && (raw[1] == 'r' || raw[1] == 'R'))) {
        isRaw = true;
        offset = 2;
    } else if (rawLen >= 2 && (raw[0] == 'b' || raw[0] == 'B')) {
        isRaw = false;
        offset = 1;
    }
    raw += offset;
    rawLen -= offset;

    int quoteLen = 1;
    if (rawLen >= 6 && (raw[0] == raw[1] && raw[1] == raw[2])) {
        quoteLen = 3;
    }

    const char* content = raw + quoteLen;
    int contentLen = rawLen - 2 * quoteLen;

    uint8_t* buffer = ALLOCATE(uint8_t, contentLen);
    int outLen = 0;

    for (int i = 0; i < contentLen; i++) {
        if (!isRaw && content[i] == '\\' && i + 1 < contentLen) {
            i++;
            switch (content[i]) {
                case 'n': buffer[outLen++] = '\n'; break;
                case 't': buffer[outLen++] = '\t'; break;
                case 'r': buffer[outLen++] = '\r'; break;
                case '\\': buffer[outLen++] = '\\'; break;
                case '\'': buffer[outLen++] = '\''; break;
                case '"': buffer[outLen++] = '\"'; break;
                case '0': buffer[outLen++] = '\0'; break;
                case 'a': buffer[outLen++] = '\a'; break;
                case 'b': buffer[outLen++] = '\b'; break;
                case 'f': buffer[outLen++] = '\f'; break;
                case 'v': buffer[outLen++] = '\v'; break;
                case 'x': {
                    if (i + 2 < contentLen) {
                        char h1 = content[i + 1];
                        char h2 = content[i + 2];
                        int v1 = (h1 >= '0' && h1 <= '9') ? (h1 - '0') : ((h1 >= 'a' && h1 <= 'f') ? (h1 - 'a' + 10) : ((h1 >= 'A' && h1 <= 'F') ? (h1 - 'A' + 10) : -1));
                        int v2 = (h2 >= '0' && h2 <= '9') ? (h2 - '0') : ((h2 >= 'a' && h2 <= 'f') ? (h2 - 'a' + 10) : ((h2 >= 'A' && h2 <= 'F') ? (h2 - 'A' + 10) : -1));
                        if (v1 >= 0 && v2 >= 0) {
                            buffer[outLen++] = (uint8_t)((v1 << 4) | v2);
                            i += 2;
                            break;
                        }
                    }
                    buffer[outLen++] = '\\';
                    buffer[outLen++] = 'x';
                    break;
                }
                default:
                    buffer[outLen++] = '\\';
                    buffer[outLen++] = content[i];
                    break;
            }
        } else {
            buffer[outLen++] = content[i];
        }
    }

    ObjBytes* bytesObj = allocateBytes(buffer, outLen);
    FREE_ARRAY(uint8_t, buffer, contentLen);
    emitConstant(OBJ_VAL(bytesObj));
}



// F-String Compiler: f"Hello {name}, 2 + 2 = {2 + 2}"
void fstring(bool canAssign) {
    (void)canAssign;
    const char* raw = parser.previous.start;
    int rawLen = parser.previous.length;

    // f"..." starts at raw + 1 + quoteLen
    int quoteLen = 1;
    if (rawLen >= 7 && (raw[1] == raw[2] && raw[2] == raw[3])) {
        quoteLen = 3;
    }

    const char* content = raw + 1 + quoteLen;
    int contentLen = rawLen - 1 - 2 * quoteLen;

    int partCount = 0;
    int i = 0;

    while (i < contentLen) {
        if (content[i] == '{' && (i + 1 < contentLen && content[i + 1] != '{')) {
            // Expression start
            i++; // skip '{'
            int exprStart = i;
            int depth = 1;
            while (i < contentLen && depth > 0) {
                if (content[i] == '{') depth++;
                else if (content[i] == '}') depth--;
                if (depth > 0) i++;
            }
            int exprLen = i - exprStart;
            if (i < contentLen && content[i] == '}') i++; // skip '}'

            /* Split the field into expression / conversion / format spec.
               Track brackets and quotes so `x[1:2]` and dict literals are not
               mistaken for a format-spec colon. */
            int specColon = -1;
            int convBang = -1;
            {
                int depth = 0;
                bool inStr = false;
                char quote = 0;
                for (int k = 0; k < exprLen; k++) {
                    char c = content[exprStart + k];
                    if (inStr) {
                        if (c == '\\' && k + 1 < exprLen) { k++; continue; }
                        if (c == quote) inStr = false;
                        continue;
                    }
                    if (c == '"' || c == '\'') { inStr = true; quote = c; continue; }
                    if (c == '(' || c == '[' || c == '{') { depth++; continue; }
                    if (c == ')' || c == ']' || c == '}') { if (depth > 0) depth--; continue; }
                    if (depth != 0) continue;
                    if (c == ':' && specColon < 0) specColon = k;
                    else if (c == '!' && k + 1 < exprLen && content[exprStart + k + 1] != '=' &&
                             convBang < 0) convBang = k;
                }
            }
            int fieldEnd = exprLen;
            if (convBang >= 0 && (specColon < 0 || convBang < specColon)) fieldEnd = convBang;
            else if (specColon >= 0) fieldEnd = specColon;
            char conversion = 0;
            if (convBang >= 0 && (specColon < 0 || convBang < specColon) && convBang + 1 < exprLen) {
                conversion = content[exprStart + convBang + 1];
            }
            int specStart = -1;
            int specLen = 0;
            if (specColon >= 0 && (convBang < 0 || specColon > convBang)) {
                specStart = specColon + 1;
                specLen = exprLen - specStart;
            }

            /* PEP 498 debug fields: f'{name=}' preserves spelling and uses
               repr(value) by default. The closing '=' is not Python
               expression syntax. Keep whitespace after '=' in the prefix. */
            int last = fieldEnd;
            while (last > 0 && (content[exprStart + last - 1] == ' ' ||
                                content[exprStart + last - 1] == '\t')) --last;
            bool debug = last > 1 && content[exprStart + last - 1] == '=' &&
                         content[exprStart + last - 2] != '=' &&
                         content[exprStart + last - 2] != '!' &&
                         content[exprStart + last - 2] != '<' &&
                         content[exprStart + last - 2] != '>';
            int evalLen = debug ? last - 1 : fieldEnd;
            if (debug) {
                emitConstant(OBJ_VAL(copyString(content + exprStart, last)));
                partCount++;
                if (partCount > 1) emitByte(OP_ADD);
            }
            char* exprStr = ALLOCATE(char, evalLen + 1);
            memcpy(exprStr, content + exprStart, evalLen);
            exprStr[evalLen] = '\0';

            /* Debug fields and !r use repr; !s (and ordinary fields) use str.
               With a format spec the raw value goes straight to format() when
               no conversion was requested: f"{x:.2f}" must format the number,
               not str(x). */
            bool useRepr = (debug && specLen == 0) || conversion == 'r' || conversion == 'a';
            bool applyConversion = (specLen == 0) || conversion != 0;
            Token strTok = useRepr
                ? (Token){.start = "repr", .length = 4}
                : (Token){.start = "str", .length = 3};

            if (specLen > 0) {
                Token fmtTok = {.start = "format", .length = 6};
                int fmtConst = identifierConstant(&fmtTok);
                emitConstOp(OP_GET_GLOBAL, OP_GET_GLOBAL_16, fmtConst);
            }
            if (applyConversion) {
                int strConst = identifierConstant(&strTok);
                emitConstOp(OP_GET_GLOBAL, OP_GET_GLOBAL_16, strConst);
            }

            // Compile the expression in a sub-compiler context
            Lexer savedLexer = lexer;
            Token savedPrev = parser.previous;
            Token savedCurr = parser.current;

            initLexer(exprStr);
            lexer.parenDepth = 1; /* f-string interp: suppress NEWLINE */
            parser.current = scanToken();
            expression();

            lexer = savedLexer;
            parser.previous = savedPrev;
            parser.current = savedCurr;

            // str(expr) / repr(expr) when needed, then format(value, spec)
            if (applyConversion) emitBytes(OP_CALL, 1);
            if (specLen > 0) {
                emitConstant(OBJ_VAL(copyString(content + exprStart + specStart, specLen)));
                emitBytes(OP_CALL, 2);
            }

            FREE_ARRAY(char, exprStr, evalLen + 1);

            partCount++;
            if (partCount > 1) {
                emitByte(OP_ADD);
            }
        } else {
            // Collect literal string chunk (supporting escaped '{{' and '}}')
            int chunkStart = i;
            while (i < contentLen) {
                if (content[i] == '{') {
                    if (i + 1 < contentLen && content[i + 1] == '{') {
                        i += 2;
                    } else {
                        break;
                    }
                } else if (content[i] == '}') {
                    if (i + 1 < contentLen && content[i + 1] == '}') {
                        i += 2;
                    } else {
                        i++;
                    }
                } else if (content[i] == '\\' && i + 1 < contentLen) {
                    i += 2;
                } else {
                    i++;
                }
            }
            int chunkLen = i - chunkStart;
            if (chunkLen > 0) {
                char* chunk = ALLOCATE(char, chunkLen + 1);
                int out = 0;
                for (int k = chunkStart; k < i; ) {
                    if (content[k] == '{' && k + 1 < i && content[k + 1] == '{') {
                        chunk[out++] = '{';
                        k += 2;
                    } else if (content[k] == '}' && k + 1 < i && content[k + 1] == '}') {
                        chunk[out++] = '}';
                        k += 2;
                    } else if (content[k] == '\\' && k + 1 < i) {
                        k++;
                        switch (content[k]) {
                            case 'n': chunk[out++] = '\n'; break;
                            case 't': chunk[out++] = '\t'; break;
                            case 'r': chunk[out++] = '\r'; break;
                            case '\\': chunk[out++] = '\\'; break;
                            case '"': chunk[out++] = '"'; break;
                            case '\'': chunk[out++] = '\''; break;
                            default: chunk[out++] = content[k]; break;
                        }
                        k++;
                    } else {
                        chunk[out++] = content[k++];
                    }
                }
                chunk[out] = '\0';

                emitConstant(OBJ_VAL(takeString(chunk, out)));
                partCount++;
                if (partCount > 1) {
                    emitByte(OP_ADD);
                }
            }
        }
    }

    if (partCount == 0) {
        emitConstant(OBJ_VAL(copyString("", 0)));
    }
}


/* ---- P1-7: fused string-concat chain peephole ---------------------------
 * Patterns (flat chains only):
 *   =  form: [GET_LOCAL k] P1 (ADD Pk)* ADD     (trailingAdd = true)
 *   += form: [GET_LOCAL k] P1 (ADD Pk)*         (trailingAdd = false)
 *
 * The chain base is the value read from local k. Every instruction inside a
 * part is checked for how many stack values it POPS: an instruction may only
 * touch values pushed since the part began (depth counts values above the
 * base). That guard is what separates a real concat chain from arithmetic that
 * merely ends in "+": in `a * b + c` the MULTIPLY pops the base as well, so
 * the expression is not fused and the unfused bytecode (which is the only
 * correct one -- OP_CONCAT_LOCAL falls back to OP_ADD, but the *parts* would
 * be wrong) is kept. A delimiter ADD is one that runs with exactly one value
 * above the base; a nested ADD inside a part runs with two or more.
 *
 * Parts allow only a whitelist of simple instructions; anything unknown
 * aborts the fusion and the original bytecode is kept (zero semantic risk).
 * On success the GET and the delimiter ADDs are deleted and chunk->count is
 * left at the position where OP_CONCAT_LOCAL (slot, count) must be emitted.
 * Returns the source slot k, or -1 (keep unfused bytecode). */
static int concatPartOpInfo(uint8_t op, int* pops, int* pushes) {
    *pops = 0;
    *pushes = 1;
    switch (op) {
        case OP_CONSTANT:        return 2;
        case OP_CONSTANT_16:     return 3;
        case OP_NONE: case OP_UNBOUND: case OP_TRUE: case OP_FALSE:
                                 return 1;
        case OP_GET_LOCAL:       return 2;
        case OP_GET_LOCAL_0: case OP_GET_LOCAL_1: case OP_GET_LOCAL_2:
        case OP_GET_LOCAL_3: case OP_GET_LOCAL_4: case OP_GET_LOCAL_5:
        case OP_GET_LOCAL_6: case OP_GET_LOCAL_7:
                                 return 1;
        case OP_GET_GLOBAL:      return 2;
        case OP_GET_GLOBAL_16:   return 3;
        case OP_GET_GLOBAL_SLOT: return 2;
        case OP_GET_UPVALUE:     return 2;
        case OP_DUP:             return 1;
        case OP_NEGATE: case OP_NOT: case OP_BIT_NOT:
                                 *pops = 1; *pushes = 1; return 1;
        case OP_SWAP:            *pops = 2; *pushes = 2; return 1;
        case OP_CALL_0:          *pops = 1; *pushes = 1; return 1;
        case OP_CALL_1:          *pops = 2; *pushes = 1; return 1;
        case OP_CALL_2:          *pops = 3; *pushes = 1; return 1;
        case OP_CALL_3:          *pops = 4; *pushes = 1; return 1;
        /* OP_CALL's argc is read from the instruction stream by the caller. */
        case OP_CALL:            *pops = 1; *pushes = 1; return 2;
        case OP_BIT_OR: case OP_BIT_XOR: case OP_SHIFT_LEFT: case OP_SHIFT_RIGHT:
        case OP_SUBTRACT: case OP_MULTIPLY: case OP_DIVIDE:
        case OP_FLOOR_DIVIDE: case OP_MODULO: case OP_POWER:
        case OP_BIT_AND:
        case OP_EQUAL: case OP_NOT_EQUAL: case OP_IS: case OP_IS_NOT:
        case OP_LESS: case OP_LESS_EQUAL:
        case OP_GREATER: case OP_GREATER_EQUAL:
        case OP_IN:
                                 *pops = 2; *pushes = 1; return 1;
        default:                 return -1;
    }
}

static int tryFuseConcatChain(Chunk* chunk, int start, bool trailingAdd, int* outCount) {
    *outCount = 0;
    if (chunk == NULL || start < 0 || start + 1 >= chunk->count) return -1;
    uint8_t* code = chunk->code;
    int i = start;
    int slot;
    uint8_t op0 = code[i];
    if (op0 == OP_GET_LOCAL && i + 1 < chunk->count) { slot = code[i + 1]; i += 2; }
    else if (op0 >= OP_GET_LOCAL_0 && op0 <= OP_GET_LOCAL_7) { slot = op0 - OP_GET_LOCAL_0; i += 1; }
    else return -1;

    int addPos[256];
    int delims = 0;
    int depth = 0; /* values pushed since the chain base */
    for (;;) {
        int partStart = i;
        while (i < chunk->count) {
            uint8_t op = code[i];
            if (op == OP_ADD) {
                if (depth == 1) break;                  /* top-level delimiter */
                if (depth >= 2) {                       /* nested ADD in a part */
                    depth -= 1;
                    i += 1;
                    continue;
                }
                return -1;                              /* would consume the base */
            }
            int pops = 0, pushes = 1;
            int sz = concatPartOpInfo(op, &pops, &pushes);
            if (sz < 0 || i + sz > chunk->count) return -1;
            if (op == OP_CALL) {
                pops = (int)code[i + 1] + 1; /* callee + argc args */
            }
            /* Popping the base means this is arithmetic on the chain's value,
               not a concat part: `a * b + c` must stay unfused. */
            if (pops > depth) return -1;
            depth += pushes - pops;
            if (depth < 0 || depth > 64) return -1;
            i += sz;
        }
        if (i == partStart) return -1;            /* empty part */
        if (i >= chunk->count) {
            if (!trailingAdd) {
                if (depth != 1) return -1;        /* must end as base+part */
                break;                            /* += form: clean end */
            }
            return -1;                            /* = form missing final ADD */
        }
        addPos[delims++] = i;                     /* delimiter ADD */
        i += 1;
        depth = 0;
        if (delims >= 256) return -1;
        if (i >= chunk->count) {
            if (trailingAdd) break;               /* = form: final ADD done */
            return -1;                            /* += form: dangling ADD */
        }
    }

    int nParts = trailingAdd ? delims : delims + 1;
    if (nParts < 1 || nParts > 255) return -1;

    /* Rewrite: drop final ADD (= form), then intermediate ADDs (desc), then GET. */
    if (trailingAdd) {
        chunk->count = addPos[delims - 1];
    }
    for (int j = delims - 2; j >= 0; j--) {
        int p = addPos[j];
        memmove(code + p, code + p + 1, (size_t)(chunk->count - p - 1));
        chunk->count--;
    }
    int getLen = (code[start] == OP_GET_LOCAL) ? 2 : 1;
    memmove(code + start, code + start + getLen, (size_t)(chunk->count - start - getLen));
    chunk->count -= getLen;

    *outCount = nParts;
    return slot;
}

void namedVariable(Token name, bool canAssign) {
    uint8_t getOp, setOp;
    uint8_t getOp16 = 0, setOp16 = 0;
    int arg = resolveLocal(current, &name);

    if (arg != -1) {
        getOp = OP_GET_LOCAL;
        setOp = OP_SET_LOCAL;
    } else if ((arg = resolveUpvalue(current, &name)) != -1) {
        getOp = OP_GET_UPVALUE;
        setOp = OP_SET_UPVALUE;
    } else {
        arg = identifierConstant(&name);
        getOp = OP_GET_GLOBAL;
        getOp16 = OP_GET_GLOBAL_16;
        setOp = OP_SET_GLOBAL;
        setOp16 = OP_SET_GLOBAL_16;
    }

    /* Nullish assignment: evaluate RHS exactly once, only when the
     * existing binding is None. Unlike ?? this is an lvalue operation.
     * Preserve non-None values including 0, false and empty containers. */
    if (canAssign && match(TOKEN_QUESTION_QUESTION_EQUAL)) {
        if (current && current->strictPython) {
            error("Rudy operator '?\?=' is disabled in strict Python mode.");
            return;
        }
        if (getOp16) emitConstOp(getOp, getOp16, arg);
        else if (getOp == OP_GET_LOCAL && arg <= 7)
            emitByte((uint8_t)(OP_GET_LOCAL_0 + arg));
        else emitBytes(getOp, (uint8_t)arg);
        emitByte(OP_DUP);
        emitByte(OP_NONE);
        emitByte(OP_EQUAL);
        int keepExisting = emitJump(OP_JUMP_IF_FALSE);
        emitByte(OP_POP); /* equality true */
        emitByte(OP_POP); /* old None */
        expression();
        if (setOp16) emitConstOp(setOp, setOp16, arg);
        else if (setOp == OP_SET_LOCAL && arg <= 7)
            emitByte((uint8_t)(OP_SET_LOCAL_0 + arg));
        else emitBytes(setOp, (uint8_t)arg);
        int endJump = emitJump(OP_JUMP);
        patchJump(keepExisting);
        emitByte(OP_POP); /* equality false; existing value stays */
        patchJump(endJump);
        return;
    }

    if (canAssign && match(TOKEN_WALRUS)) {
        expression();
        if (setOp16 != 0) {
            emitConstOp(setOp, setOp16, arg);
        } else if (setOp == OP_SET_LOCAL && arg >= 0 && arg <= 7) {
            emitByte((uint8_t)(OP_SET_LOCAL_0 + arg));
        } else {
            emitBytes(setOp, (uint8_t)arg);
        }
        return;
    }

    if (canAssign && match(TOKEN_EQUAL)) {
        int rhsStart = currentChunk()->count;
        expression();
        Chunk* chunk = currentChunk();
        if (getOp == OP_GET_LOCAL && chunk->count >= 2 &&
            chunk->code[chunk->count - 1] == OP_ADD_INT_1 &&
            ((arg <= 7 && chunk->code[chunk->count - 2] == OP_GET_LOCAL_0 + arg) ||
             (chunk->count >= 3 && chunk->code[chunk->count - 3] == OP_GET_LOCAL && chunk->code[chunk->count - 2] == (uint8_t)arg))) {
            if (arg <= 7) chunk->count -= 2;
            else chunk->count -= 3;
            emitBytes(OP_INCR_LOCAL, (uint8_t)arg);
            current->lastOp = OP_INCR_LOCAL;
            return;
        }
        if (getOp == OP_GET_LOCAL && chunk->count >= 2 &&
            chunk->code[chunk->count - 1] == OP_SUB_INT_1 &&
            ((arg <= 7 && chunk->code[chunk->count - 2] == OP_GET_LOCAL_0 + arg) ||
             (chunk->count >= 3 && chunk->code[chunk->count - 3] == OP_GET_LOCAL && chunk->code[chunk->count - 2] == (uint8_t)arg))) {
            if (arg <= 7) chunk->count -= 2;
            else chunk->count -= 3;
            emitBytes(OP_DECR_LOCAL, (uint8_t)arg);
            current->lastOp = OP_DECR_LOCAL;
            return;
        }
        /* P1-7: fuse flat `s = s + p1 + ... + pN` chains into one opcode. */
        if (getOp == OP_GET_LOCAL) {
            int nParts = 0;
            int fuseSlot = tryFuseConcatChain(chunk, rhsStart, true, &nParts);
            if (fuseSlot >= 0) {
                emitBytes(OP_CONCAT_LOCAL, (uint8_t)fuseSlot);
                emitByte((uint8_t)nParts);
                current->lastOp = OP_CONCAT_LOCAL;
            }
        }
        if (setOp16 != 0) {
            emitConstOp(setOp, setOp16, arg);
            current->lastOp = (arg <= UINT8_MAX) ? setOp : setOp16;
        } else if (setOp == OP_SET_LOCAL && arg >= 0 && arg <= 7) {
            emitByte((uint8_t)(OP_SET_LOCAL_0 + arg));
            current->lastOp = (uint8_t)(OP_SET_LOCAL_0 + arg);
        } else {
            emitBytes(setOp, (uint8_t)arg);
            current->lastOp = setOp;
        }
        return;
    }

    uint8_t augOp = canAssign ? matchAugmentedOp() : 0;
    if (augOp != 0) {
        if (augOp == OP_ADD && getOp == OP_GET_LOCAL && check(TOKEN_INT) && parser.current.length == 1 && parser.current.start[0] == '1') {
            advance();
            emitBytes(OP_INCR_LOCAL, (uint8_t)arg);
            current->lastOp = OP_INCR_LOCAL;
            return;
        }
        if (augOp == OP_SUBTRACT && getOp == OP_GET_LOCAL && check(TOKEN_INT) && parser.current.length == 1 && parser.current.start[0] == '1') {
            advance();
            emitBytes(OP_DECR_LOCAL, (uint8_t)arg);
            current->lastOp = OP_DECR_LOCAL;
            return;
        }
        int augStart = currentChunk()->count;
        if (getOp16 != 0) {
            emitConstOp(getOp, getOp16, arg);
        } else if (getOp == OP_GET_LOCAL && arg >= 0 && arg <= 7) {
            emitByte((uint8_t)(OP_GET_LOCAL_0 + arg));
        } else {
            emitBytes(getOp, (uint8_t)arg);
        }
        expression();
        /* P1-7: fuse flat `s += p1 + ... + pN` chains into one opcode. */
        bool fusedConcat = false;
        if (augOp == OP_ADD && getOp == OP_GET_LOCAL) {
            int nParts = 0;
            int fuseSlot = tryFuseConcatChain(currentChunk(), augStart, false, &nParts);
            if (fuseSlot >= 0) {
                emitBytes(OP_CONCAT_LOCAL, (uint8_t)fuseSlot);
                emitByte((uint8_t)nParts);
                current->lastOp = OP_CONCAT_LOCAL;
                fusedConcat = true;
            }
        }
        if (!fusedConcat) emitByte(augOp);
        if (setOp16 != 0) {
            emitConstOp(setOp, setOp16, arg);
        } else if (setOp == OP_SET_LOCAL && arg >= 0 && arg <= 7) {
            emitByte((uint8_t)(OP_SET_LOCAL_0 + arg));
        } else {
            emitBytes(setOp, (uint8_t)arg);
        }
        return;
    }

    if (getOp16 != 0) {
        emitConstOp(getOp, getOp16, arg);
    } else if (getOp == OP_GET_LOCAL && arg >= 0 && arg <= 7) {
        emitByte((uint8_t)(OP_GET_LOCAL_0 + arg));
    } else {
        emitBytes(getOp, (uint8_t)arg);
    }
}

void variable(bool canAssign) {
    /* Task 42: bare-param arrow sugar `x => expr` - lower to a
     * one-param lambda instead of reading the identifier as a
     * variable. */
    if (check(TOKEN_FAT_ARROW)) {
        if (current && current->strictPython) {
            error("Rudy operator '=>' is disabled in strict Python mode.");
            return;
        }
        arrowLambdaSingle();
        return;
    }
    namedVariable(parser.previous, canAssign);
}

void super_(bool canAssign) {
    (void)canAssign;
    if (currentClass == NULL) {
        error("Can't use 'super' outside of a class.");
    } else if (!currentClass->hasSuperclass) {
        error("Can't use 'super' in a class with no superclass.");
    }

    if (match(TOKEN_LPAREN)) {
        consume(TOKEN_RPAREN, "Expected ')' after 'super'.");
    }

    consume(TOKEN_DOT, "Expected '.' after 'super'.");
    consume(TOKEN_IDENTIFIER, "Expected superclass method name.");
    int name = identifierConstant(&parser.previous);

    namedVariable((Token){.start = "self", .length = 4}, false);

    if (match(TOKEN_LPAREN)) {
        uint8_t argCount = argumentList(NULL, NULL);
        namedVariable((Token){.start = "super", .length = 5}, false);
        emitBytes(OP_SUPER_INVOKE, (uint8_t)name);
        emitByte(argCount);
    } else {
        namedVariable((Token){.start = "super", .length = 5}, false);
        emitBytes(OP_GET_SUPER, (uint8_t)name);
    }
}

static bool tryFoldUnary(TokenType op, Chunk* chunk, int operandStartOffset) {
    int operandEndOffset = chunk->count;
    Value rVal; int rLen = 0;
    if (!inspectConstant(chunk, operandEndOffset, &rVal, &rLen)) return false;
    if (rLen != (operandEndOffset - operandStartOffset)) return false;

    Value folded = NONE_VAL;
    bool canFold = false;

    switch (op) {
        case TOKEN_MINUS:
            if (IS_INT(rVal)) {
                if (AS_INT(rVal) != INT64_MIN) {
                    folded = INT_VAL(-AS_INT(rVal));
                    canFold = true;
                }
            } else if (IS_BIGINT(rVal)) {
                folded = bigIntToCanonicalValue(bigIntNegate(AS_BIGINT(rVal)));
                canFold = true;
            }
            else if (IS_FLOAT(rVal)) { folded = FLOAT_VAL(-AS_FLOAT(rVal)); canFold = true; }
            else if (IS_BOOL(rVal)) { folded = INT_VAL(AS_BOOL(rVal) ? -1 : 0); canFold = true; }
            break;
        case TOKEN_NOT:
            folded = BOOL_VAL(!isTruthy(rVal));
            canFold = true;
            break;
        case TOKEN_TILDE:
            if (IS_INT(rVal)) { folded = INT_VAL(~AS_INT(rVal)); canFold = true; }
            else if (IS_BOOL(rVal)) { folded = INT_VAL(~(int64_t)(AS_BOOL(rVal) ? 1 : 0)); canFold = true; }
            break;
        case TOKEN_PLUS:
            if (IS_NUMBER(rVal)) { folded = rVal; canFold = true; }
            else if (IS_BOOL(rVal)) { folded = INT_VAL(AS_BOOL(rVal) ? 1 : 0); canFold = true; }
            break;
        default: break;
    }

    if (canFold) {
        chunk->count -= rLen;
        emitConstant(folded);
        return true;
    }
    return false;
}

void unary(bool canAssign) {
    (void)canAssign;
    TokenType operatorType = parser.previous.type;
    int operandStartOffset = currentChunk()->count;

    parsePrecedence(operatorType == TOKEN_NOT ? PREC_NOT : PREC_UNARY);

    if (tryFoldUnary(operatorType, currentChunk(), operandStartOffset)) {
        return;
    }

    switch (operatorType) {
        case TOKEN_NOT:   emitByte(OP_NOT); break;
        case TOKEN_MINUS: emitByte(OP_NEGATE); break;
        case TOKEN_TILDE: emitByte(OP_BIT_NOT); break;
        case TOKEN_PLUS:  break;
        default: return;
    }
}

void and_(bool canAssign) {
    (void)canAssign;
    current->hasLogicalOp = true;
    int endJump = emitJump(OP_JUMP_IF_FALSE);

    emitByte(OP_POP);
    parsePrecedence(PREC_AND);

    patchJump(endJump);
}

void or_(bool canAssign) {
    (void)canAssign;
    current->hasLogicalOp = true;
    int elseJump = emitJump(OP_JUMP_IF_TRUE);

    emitByte(OP_POP);
    parsePrecedence(PREC_OR);

    patchJump(elseJump);
}

void conditional(bool canAssign) {
    (void)canAssign;
    int startIdx = current->exprStartChunkOffset;
    int aLen = currentChunk()->count - startIdx;
    if (aLen < 0) aLen = 0;

    uint8_t* savedCode = (uint8_t*)malloc(aLen > 0 ? aLen : 1);
    int* savedLines = (int*)malloc((aLen > 0 ? aLen : 1) * sizeof(int));
    if (aLen > 0) {
        memcpy(savedCode, currentChunk()->code + startIdx, aLen);
        memcpy(savedLines, currentChunk()->lines + startIdx, aLen * sizeof(int));
        currentChunk()->count = startIdx;
    }

    parsePrecedence(PREC_CONDITIONAL + 1);

    int thenJump = emitJump(OP_POP_JUMP_IF_FALSE);

    for (int i = 0; i < aLen; i++) {
        emitByte(savedCode[i]);
        currentChunk()->lines[currentChunk()->count - 1] = savedLines[i];
    }
    free(savedCode);
    free(savedLines);

    int elseJump = emitJump(OP_JUMP);

    patchJump(thenJump);

    consume(TOKEN_ELSE, "Expected 'else' after conditional expression.");

    parsePrecedence(PREC_CONDITIONAL);

    patchJump(elseJump);
}

/* Task 42: shared tail for lambda / arrow sugar - compile the single
 * expression body, close the nested function, and emit its closure.
 * declLine stamps OP_CLOSURE + the upvalue capture bytes (KI-28, Task 37). */
static void finishLambdaBody(int declLine, Compiler* fnCompiler) {
    expression();
    emitByte(OP_RETURN);

    ObjFunction* fn = endCompiler();
    push(OBJ_VAL(fn));
    int constIdx = makeConstant(OBJ_VAL(fn));
    emitConstOpAtLine(declLine, OP_CLOSURE, OP_CLOSURE_16, constIdx);

    for (int i = 0; i < fn->upvalueCount; i++) {
        emitByteAtLine(declLine, fnCompiler->upvalues[i].isLocal ? 1 : 0);
        emitByteAtLine(declLine, fnCompiler->upvalues[i].index);
    }
    pop();
}

void lambdaExpression(bool canAssign) {
    (void)canAssign;
    Compiler compiler;
    /* KI-28 (Task 37): attribute the lambda closure to the lambda
     * keyword's line (parser.previous at prefix-rule entry). */
    int declLine = parser.previous.line;
    initCompiler(&compiler, TYPE_FUNCTION);
    beginScope();

    bool sawDefault = false;
    bool keywordOnly = false;
    if (!check(TOKEN_COLON)) {
        do {
            if (match(TOKEN_STAR)) {
                if (keywordOnly) {
                    error("Duplicate '*' in lambda parameters.");
                    return;
                }
                if (!check(TOKEN_COMMA)) {
                    error("Only bare '*' keyword-only separator is supported in lambda.");
                    return;
                }
                keywordOnly = true;
                current->function->kwOnlyStart = current->function->arity;
                continue;
            }
            consume(TOKEN_IDENTIFIER, "Expected parameter name in lambda.");
            Token parameter = parser.previous;
            int paramIndex = current->function->arity++;
            if (current->function->arity > MAX_FUNCTION_PARAMS) {
                errorAtCurrent("Too many lambda parameters.");
                return;
            }
            bool hasDefault = match(TOKEN_EQUAL);
            if (hasDefault) {
                if (!keywordOnly) sawDefault = true;
                Value value = NONE_VAL;
                if (!parseDefaultLiteral(&value)) return;
                if (current->function->defaultCount >= MAX_FUNCTION_PARAMS) {
                    errorAtCurrent("Too many lambda defaults.");
                    return;
                }
                int idx = current->function->defaultCount++;
                current->function->defaults[idx] = value;
                current->function->defaultForParam[paramIndex] = (int16_t)idx;
            } else if (sawDefault && !keywordOnly) {
                errorAt(&parameter, "parameter without a default follows parameter with a default");
            }
            if (current->function->paramNameCount < MAX_FUNCTION_PARAMS)
                current->function->paramNames[current->function->paramNameCount++] =
                    compilerInternIdentifier(&parameter);
            declareVariable(&parameter);
            markInitialized();
        } while (match(TOKEN_COMMA));
    }
    current->function->minArity = current->function->arity - current->function->defaultCount;
    consume(TOKEN_COLON, "Expected ':' after lambda parameters.");

    finishLambdaBody(declLine, &compiler);
}

/* Task 42: arrow sugar, single bare parameter - `x => expr`. Entered from
 * variable() with parser.previous = the parameter identifier and
 * parser.current = '=>'. KI-28 style: the closure is stamped with the
 * '=>' token's line. */
static void arrowLambdaSingle(void) {
    Compiler compiler;
    initCompiler(&compiler, TYPE_FUNCTION);
    beginScope();

    current->function->arity++;
    if (current->function->arity > 255) {
        errorAtCurrent("Can't have more than 255 parameters.");
    }
    declareVariable(&parser.previous);
    markInitialized();

    consume(TOKEN_FAT_ARROW, "Expected '=>' after arrow parameter.");
    int declLine = parser.previous.line;
    finishLambdaBody(declLine, &compiler);
}

/* Task 42: arrow sugar, parenthesized parameter list - `(a, b) => expr`
 * or `() => expr`. Entered from grouping() with parser.previous = '('
 * after lexerProbeArrowParams() validated the token shape. Bare
 * identifiers only; trailing comma rejected (matches lambda). */
static void arrowLambdaParens(void) {
    Compiler compiler;
    initCompiler(&compiler, TYPE_FUNCTION);
    beginScope();

    if (!check(TOKEN_RPAREN)) {
        do {
            consume(TOKEN_IDENTIFIER, "Expected parameter name in arrow function.");
            current->function->arity++;
            if (current->function->arity > 255) {
                errorAtCurrent("Can't have more than 255 parameters.");
            }
            declareVariable(&parser.previous);
            markInitialized();
        } while (match(TOKEN_COMMA));
    }
    consume(TOKEN_RPAREN, "Expected ')' after arrow parameters.");
    consume(TOKEN_FAT_ARROW, "Expected '=>' after arrow parameters.");
    int declLine = parser.previous.line;
    finishLambdaBody(declLine, &compiler);
}

void awaitExpression(bool canAssign) {
    (void)canAssign;
    parsePrecedence(PREC_UNARY);
    emitByte(OP_AWAIT);
}
void yieldExpression(bool canAssign) {
    (void)canAssign;
    if (current->type == TYPE_SCRIPT) {
        error("'yield' outside function");
        return;
    }
    current->function->isGenerator = true;

    if (match(TOKEN_FROM)) {
        beginScope();

        // 1. Evaluate sequence expression -> stored in hidden slot (seq)
        parsePrecedence(PREC_ASSIGNMENT);
        emitByte(OP_ITER);
        Token hiddenSeq = {.start = "", .length = 0};
        addLocal(hiddenSeq);
        markInitialized();
        int seqSlot = current->localCount - 1;

        // 2. Hidden index = 0
        emitConstant(INT_VAL(0));
        Token hiddenIdx = {.start = "", .length = 0};
        addLocal(hiddenIdx);
        markInitialized();
        int idxSlot = current->localCount - 1;

        // 3. Cache len(seq)
        emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
        Token lenTok = {.start = "len", .length = 3};
        int lenConst = identifierConstant(&lenTok);
        emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, lenConst);
        emitByte(0);
        Token hiddenLen = {.start = "", .length = 0};
        addLocal(hiddenLen);
        markInitialized();
        int lenSlot = current->localCount - 1;

        int loopStart = currentChunk()->count;

        // Condition: idx < len(seq)
        emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
        emitBytes(OP_GET_LOCAL, (uint8_t)lenSlot);
        emitByte(OP_LESS);

        int exitJump = emitJump(OP_JUMP_IF_FALSE);
        emitByte(OP_POP); // pop condition (true path)

        // Yield item: seq[idx]
        emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
        emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
        emitByte(OP_GET_INDEX);
        emitByte(OP_YIELD);
        emitByte(OP_POP); /* yield-from loop discards the next()/send() resume value */

        // idx += 1
        emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
        emitConstant(INT_VAL(1));
        emitByte(OP_ADD);
        emitBytes(OP_SET_LOCAL, (uint8_t)idxSlot);
        emitByte(OP_POP);

        emitLoop(loopStart);

        patchJump(exitJump);
        emitByte(OP_POP); // pop condition (false path)

        endScope();

        // The yield from expression evaluates to None in this design
        emitByte(OP_NONE);
    } else {
        if (!check(TOKEN_RPAREN) && !check(TOKEN_NEWLINE) && !check(TOKEN_EOF) && !check(TOKEN_COMMA) && !check(TOKEN_RBRACKET) && !check(TOKEN_RBRACE)) {
            expression();
        } else {
            emitByte(OP_NONE);
        }
        emitByte(OP_YIELD);
        /* The resume path now pushes the sent value (or None for next()).
           Do not overwrite it: x = yield y must evaluate to send(x). */
    }
}


