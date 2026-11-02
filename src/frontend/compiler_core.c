#include "rudy/frontend/compiler_internal.h"
#include "rudy/core/utf8.h"
#include "../../third_party/quickjs/libunicode.h"
#include <limits.h>

Parser parser;
Compiler* current = NULL;
ClassCompiler* currentClass = NULL;

Chunk* currentChunk(void) {
    return &current->function->chunk;
}

void errorAt(Token* token, const char* message) {
    if (parser.panicMode) return;
    parser.panicMode = true;

    diagnosticReportCompileError(
        diagnosticGetCurrentFile(),
        token->line,
        token->column,
        (token->type == TOKEN_EOF || token->type == TOKEN_ERROR) ? NULL : token->start,
        (token->type == TOKEN_EOF || token->type == TOKEN_ERROR) ? 0 : token->length,
        message
    );
    parser.hadError = true;
}

void error(const char* message) {
    errorAt(&parser.previous, message);
}

void errorAtCurrent(const char* message) {
    errorAt(&parser.current, message);
}

void advance(void) {
    parser.previous = parser.current;

    for (;;) {
        parser.current = scanToken();
        if (parser.current.type != TOKEN_ERROR) break;

        errorAtCurrent(parser.current.start);
    }
}

void consume(TokenType type, const char* message) {
    if (parser.current.type == type) {
        advance();
        return;
    }

    errorAtCurrent(message);
}

bool check(TokenType type) {
    return parser.current.type == type;
}

bool match(TokenType type) {
    if (!check(type)) return false;
    advance();
    return true;
}

void emitByte(uint8_t byte) {
    writeChunk(currentChunk(), byte, parser.previous.line);
}

void emitBytes(uint8_t byte1, uint8_t byte2) {
    emitByte(byte1);
    emitByte(byte2);
}

/* KI-28 (Task 37): the declaration compilers finish emitting
 * OP_CLOSURE/OP_METHOD only after the nested body was compiled, at
 * which point parser.previous points past the body; these variants
 * let the declaration site's line be stamped instead. */
void emitByteAtLine(int line, uint8_t byte) {
    writeChunk(currentChunk(), byte, line);
}

void emitLoop(int loopStart) {
    emitByte(OP_LOOP);

    int offset = currentChunk()->count - loopStart + 2;
    if (offset > UINT16_MAX) error("Loop body too large.");

    emitByte((offset >> 8) & 0xff);
    emitByte(offset & 0xff);
}

int emitJump(uint8_t instruction) {
    emitByte(instruction);
    emitByte(0xff);
    emitByte(0xff);
    return currentChunk()->count - 2;
}

void patchJump(int offset) {
    int jump = currentChunk()->count - offset - 2;

    if (jump > UINT16_MAX) {
        error("Too much code to jump over.");
    }

    currentChunk()->code[offset] = (jump >> 8) & 0xff;
    currentChunk()->code[offset + 1] = jump & 0xff;
}

void emitReturn(void) {
    if (current->type == TYPE_INITIALIZER) {
        emitBytes(OP_GET_LOCAL, 0); // Return 'self'
    } else {
        emitByte(OP_NONE);
    }
    emitByte(OP_RETURN);
}

int makeConstant(Value value) {
    int constant = addConstant(currentChunk(), value);
    if (constant > UINT16_MAX) {
        error("Too many constants in one chunk (exceeded 65535 limit).");
        return 0;
    }

    return constant;
}

void emitConstOp(uint8_t op8, uint8_t op16, int constant) {
    if (constant <= UINT8_MAX) {
        emitBytes(op8, (uint8_t)constant);
    } else if (constant <= UINT16_MAX) {
        emitByte(op16);
        emitByte((uint8_t)((constant >> 8) & 0xff));
        emitByte((uint8_t)(constant & 0xff));
    } else {
        error("Too many constants in one chunk (exceeded 65535 limit).");
    }
}

void emitConstOpAtLine(int line, uint8_t op8, uint8_t op16, int constant) {
    if (constant <= UINT8_MAX) {
        emitByteAtLine(line, op8);
        emitByteAtLine(line, (uint8_t)constant);
    } else if (constant <= UINT16_MAX) {
        emitByteAtLine(line, op16);
        emitByteAtLine(line, (uint8_t)((constant >> 8) & 0xff));
        emitByteAtLine(line, (uint8_t)(constant & 0xff));
    } else {
        error("Too many constants in one chunk (exceeded 65535 limit).");
    }
}

void emitConstant(Value value) {
    int constant = addConstant(currentChunk(), value);
    if (constant <= UINT8_MAX) {
        emitBytes(OP_CONSTANT, (uint8_t)constant);
    } else if (constant <= UINT16_MAX) {
        emitByte(OP_CONSTANT_16);
        emitByte((uint8_t)((constant >> 8) & 0xff));
        emitByte((uint8_t)(constant & 0xff));
    } else {
        error("Too many constants in one chunk (exceeded 65535 limit).");
    }
}

bool inspectConstant(Chunk* chunk, int endOffset, Value* outVal, int* outLen) {
    if (endOffset <= 0) return false;
    uint8_t op1 = chunk->code[endOffset - 1];
    if (op1 == OP_TRUE) {
        *outVal = BOOL_VAL(true);
        *outLen = 1;
        return true;
    }
    if (op1 == OP_FALSE) {
        *outVal = BOOL_VAL(false);
        *outLen = 1;
        return true;
    }
    if (op1 == OP_NONE) {
        *outVal = NONE_VAL;
        *outLen = 1;
        return true;
    }
    if (endOffset >= 2 && chunk->code[endOffset - 2] == OP_CONSTANT) {
        uint8_t cIdx = chunk->code[endOffset - 1];
        if (cIdx < chunk->constants.count) {
            *outVal = chunk->constants.values[cIdx];
            *outLen = 2;
            return true;
        }
    }
    if (endOffset >= 3 && chunk->code[endOffset - 3] == OP_CONSTANT_16) {
        uint16_t cIdx = ((uint16_t)chunk->code[endOffset - 2] << 8) | chunk->code[endOffset - 1];
        if (cIdx < chunk->constants.count) {
            *outVal = chunk->constants.values[cIdx];
            *outLen = 3;
            return true;
        }
    }
    return false;
}

void initCompiler(Compiler* compiler, FunctionType type) {
    compiler->enclosing = current;
    compiler->function = NULL;
    compiler->type = type;
    compiler->localCount = 0;
    compiler->scopeDepth = 0;
    compiler->currentLoop = NULL;
    compiler->currentClass = currentClass;
    compiler->lastOp = 0;
    compiler->hasLogicalOp = false;
    compiler->explicitGlobalCount = 0;
    compiler->explicitNonlocalCount = 0;
    compiler->exprStartChunkOffset = 0;
    compiler->lastCmpOffset = -1;
    compiler->strictPython = (compiler->enclosing != NULL) ? compiler->enclosing->strictPython : false;
    compiler->function = newFunction();
    compiler->function->isPythonDialect = compiler->strictPython;
    current = compiler;

    if (type != TYPE_SCRIPT) {
        current->function->name = compilerInternIdentifier(&parser.previous);
    }

    Local* local = &current->locals[current->localCount++];
    local->depth = 0;
    local->isCaptured = false;
    if (type == TYPE_METHOD || type == TYPE_INITIALIZER) {
        local->name.start = "self";
        local->name.length = 4;
    } else {
        local->name.start = "";
        local->name.length = 0;
    }
}

ObjFunction* endCompiler(void) {
    emitReturn();
    ObjFunction* function = current->function;

#ifdef DEBUG_PRINT_CODE
    if (!parser.hadError) {
        printf("=== %s ===\n", function->name != NULL ? objStringChars(function->name) : "<script>");
    }
#endif

    current = current->enclosing;
    return function;
}

void beginScope(void) {
    current->scopeDepth++;
}

void endScope(void) {
    current->scopeDepth--;

    while (current->localCount > 0 &&
           current->locals[current->localCount - 1].depth > current->scopeDepth) {
        if (current->locals[current->localCount - 1].isCaptured) {
            emitByte(OP_CLOSE_UPVALUE);
        } else {
            emitByte(OP_POP);
        }
        current->localCount--;
    }
}



/* CPython normalizes identifiers to NFKC. Reuse Rudy's already-linked
 * vendored QuickJS Unicode normalization engine (MIT licensed).
 * ASCII identifiers keep their allocation-free fast path. The token's
 * original source span remains unchanged for diagnostics. */
static char* normalizedIdentifierBytes(const Token* token, int* length) {
    *length = token->length;
    if (!current || !current->strictPython || token->length <= 0) return NULL;
    bool hasUnicode = false;
    for (int i = 0; i < token->length; ++i) {
        if ((unsigned char)token->start[i] >= 0x80) { hasUnicode = true; break; }
    }
    if (!hasUnicode) return NULL;

    uint32_t* input = (uint32_t*)malloc((size_t)token->length * sizeof(uint32_t));
    if (!input) { error("Out of memory normalizing identifier."); return NULL; }
    int count = 0;
    for (int off = 0; off < token->length;) {
        const unsigned char* c = (const unsigned char*)token->start + off;
        int width = rudyUtf8Span(token->start + off, token->length - off);
        uint32_t scalar = width == 1 ? c[0] :
                          width == 2 ? (((uint32_t)(c[0] & 31) << 6) | (c[1] & 63)) :
                          width == 3 ? (((uint32_t)(c[0] & 15) << 12) | ((uint32_t)(c[1] & 63) << 6) | (c[2] & 63)) :
                                       (((uint32_t)(c[0] & 7) << 18) | ((uint32_t)(c[1] & 63) << 12) | ((uint32_t)(c[2] & 63) << 6) | (c[3] & 63));
        input[count++] = scalar;
        off += width;
    }

    uint32_t* normalized = NULL;
    int normalizedCount = unicode_normalize(&normalized, input, count, UNICODE_NFKC, NULL, NULL);
    free(input);
    if (normalizedCount < 0 || normalizedCount > INT_MAX / 4) {
        free(normalized);
        error("Out of memory normalizing identifier.");
        return NULL;
    }
    char* output = (char*)malloc((size_t)normalizedCount * 4 + 1);
    if (!output) {
        free(normalized);
        error("Out of memory normalizing identifier.");
        return NULL;
    }
    int used = 0;
    for (int i = 0; i < normalizedCount; ++i) {
        uint32_t cp = normalized[i];
        if (cp <= 0x7fu) output[used++] = (char)cp;
        else if (cp <= 0x7ffu) {
            output[used++] = (char)(0xc0u | (cp >> 6));
            output[used++] = (char)(0x80u | (cp & 63u));
        } else if (cp <= 0xffffu) {
            output[used++] = (char)(0xe0u | (cp >> 12));
            output[used++] = (char)(0x80u | ((cp >> 6) & 63u));
            output[used++] = (char)(0x80u | (cp & 63u));
        } else {
            output[used++] = (char)(0xf0u | (cp >> 18));
            output[used++] = (char)(0x80u | ((cp >> 12) & 63u));
            output[used++] = (char)(0x80u | ((cp >> 6) & 63u));
            output[used++] = (char)(0x80u | (cp & 63u));
        }
    }
    free(normalized);
    output[used] = '\0';
    *length = used;
    return output;
}

ObjString* compilerInternIdentifier(Token* token) {
    int length = 0;
    char* normalized = normalizedIdentifierBytes(token, &length);
    ObjString* result = copyString(normalized ? normalized : token->start, length);
    free(normalized);
    return result;
}

int identifierConstant(Token* name) {
    return makeConstant(OBJ_VAL(compilerInternIdentifier(name)));
}

bool identifiersEqual(Token* a, Token* b) {
    if (a->length == b->length && memcmp(a->start, b->start, a->length) == 0) return true;
    if (!current || !current->strictPython) return false;
    int la = 0, lb = 0;
    char* na = normalizedIdentifierBytes(a, &la);
    char* nb = normalizedIdentifierBytes(b, &lb);
    const char* pa = na ? na : a->start;
    const char* pb = nb ? nb : b->start;
    bool equal = la == lb && memcmp(pa, pb, (size_t)la) == 0;
    free(na);
    free(nb);
    return equal;
}

int resolveLocal(Compiler* compiler, Token* name) {
    for (int i = 0; i < compiler->explicitGlobalCount; i++) {
        if (identifiersEqual(name, &compiler->explicitGlobals[i])) {
            return -1;
        }
    }
    for (int i = 0; i < compiler->explicitNonlocalCount; i++) {
        if (identifiersEqual(name, &compiler->explicitNonlocals[i])) {
            return -1;
        }
    }

    for (int i = compiler->localCount - 1; i >= 0; i--) {
        Local* local = &compiler->locals[i];
        if (identifiersEqual(name, &local->name)) {
            if (local->depth == -1) {
                error("Can't read local variable in its own initializer.");
            }
            return i;
        }
    }

    return -1;
}

int addUpvalue(Compiler* compiler, uint8_t index, bool isLocal) {
    int upvalueCount = compiler->function->upvalueCount;

    for (int i = 0; i < upvalueCount; i++) {
        Upvalue* upvalue = &compiler->upvalues[i];
        if (upvalue->index == index && upvalue->isLocal == isLocal) {
            return i;
        }
    }

    if (upvalueCount == UINT8_COUNT) {
        error("Too many closure variables in function.");
        return 0;
    }

    compiler->upvalues[upvalueCount].isLocal = isLocal;
    compiler->upvalues[upvalueCount].index = index;
    return compiler->function->upvalueCount++;
}

int resolveUpvalue(Compiler* compiler, Token* name) {
    if (compiler->enclosing == NULL) return -1;

    for (int i = 0; i < compiler->explicitGlobalCount; i++) {
        if (identifiersEqual(name, &compiler->explicitGlobals[i])) {
            return -1;
        }
    }

    int local = resolveLocal(compiler->enclosing, name);
    if (local != -1) {
        compiler->enclosing->locals[local].isCaptured = true;
        return addUpvalue(compiler, (uint8_t)local, true);
    }

    int upvalue = resolveUpvalue(compiler->enclosing, name);
    if (upvalue != -1) {
        return addUpvalue(compiler, (uint8_t)upvalue, false);
    }

    return -1;
}

void addLocal(Token name) {
    if (current->localCount >= UINT8_COUNT) {
        error("Too many local variables in function.");
        return;
    }

    Local* local = &current->locals[current->localCount++];
    local->name = name;
    local->depth = -1;
    local->isCaptured = false;
}

void declareVariable(Token* name) {
    if (current->scopeDepth == 0) return;

    for (int i = 0; i < current->explicitGlobalCount; i++) {
        if (identifiersEqual(name, &current->explicitGlobals[i])) {
            return;
        }
    }
    for (int i = 0; i < current->explicitNonlocalCount; i++) {
        if (identifiersEqual(name, &current->explicitNonlocals[i])) {
            return;
        }
    }

    for (int i = current->localCount - 1; i >= 0; i--) {
        Local* local = &current->locals[i];
        if (local->depth != -1 && local->depth < current->scopeDepth) {
            break;
        }

        if (identifiersEqual(name, &local->name)) {
            return;
        }
    }

    addLocal(*name);
}

void markInitialized(void) {
    if (current->scopeDepth == 0) return;
    current->locals[current->localCount - 1].depth = current->scopeDepth;
}

void parseVariable(Token* name, int* arg, bool* isLocal) {
    for (int i = 0; i < current->explicitGlobalCount; i++) {
        if (identifiersEqual(name, &current->explicitGlobals[i])) {
            *arg = identifierConstant(name);
            *isLocal = false;
            return;
        }
    }

    declareVariable(name);

    if (current->scopeDepth > 0) {
        *arg = current->localCount - 1;
        *isLocal = true;
    } else {
        *arg = identifierConstant(name);
        *isLocal = false;
    }
}

uint8_t argumentList(bool* outHasVarargs, bool* outHasKwargs) {
    uint8_t posCount = 0;
    uint8_t kwCount = 0;
    bool hasVarargs = false;
    bool hasKwargs = false;
    bool hasKeywordArg = false;
    bool hasKwargsUnpack = false;
    bool hasDictOnStack = false;

    /* A bare generator expression is the sole positional call argument.
     * Example: any(x > 3 for x in values if x != 0)
     * Its parser consumes the final ')' itself. */
    if (!check(TOKEN_RPAREN) && generatorExpressionAhead()) {
        generatorExpression();
        if (outHasVarargs) *outHasVarargs = false;
        if (outHasKwargs) *outHasKwargs = false;
        return 1;
    }

    if (!check(TOKEN_RPAREN)) {
        do {
            if (check(TOKEN_RPAREN)) break;
            if (match(TOKEN_STAR)) {
                hasVarargs = true;
                expression();
            } else if (match(TOKEN_STAR_STAR)) {
                hasKwargs = true;
                hasKwargsUnpack = true;
                if (!hasDictOnStack) {
                    if (kwCount > 0) {
                        emitBytes(OP_BUILD_DICT, kwCount);
                        kwCount = 0;
                        hasDictOnStack = true;
                        emitByte(OP_DUP);
                        expression();
                        Token upTok = {.start = "update", .length = 6};
                        int upConst = identifierConstant(&upTok);
                        emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, upConst);
                        emitByte(1);
                        emitByte(OP_POP);
                    } else {
                        expression();
                        hasDictOnStack = true;
                    }
                } else {
                    emitByte(OP_DUP);
                    expression();
                    Token upTok = {.start = "update", .length = 6};
                    int upConst = identifierConstant(&upTok);
                    emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, upConst);
                    emitByte(1);
                    emitByte(OP_POP);
                }
            } else {
                bool isKeyword = false;
                if (check(TOKEN_IDENTIFIER)) {
                    const char* p = parser.current.start + parser.current.length;
                    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
                    /* Task 42: '=>' after an identifier is arrow
                     * sugar, not a keyword argument: f(x => 1)
                     * must lower to a lambda. Only '==' still wins. */
                    if (*p == '=' && *(p + 1) != '=' && *(p + 1) != '>') {
                        isKeyword = true;
                    }
                }

                if (isKeyword) {
                    hasKwargs = true;
                    hasKeywordArg = true;
                    Token kwTok = parser.current;
                    advance();
                    consume(TOKEN_EQUAL, "Expected '=' in keyword argument.");
                    if (hasDictOnStack) {
                        emitByte(OP_DUP);
                        emitConstant(OBJ_VAL(compilerInternIdentifier(&kwTok)));
                        expression();
                        emitByte(OP_SET_INDEX_POP);
                    } else {
                        emitConstant(OBJ_VAL(compilerInternIdentifier(&kwTok)));
                        expression();
                        kwCount++;
                    }
                } else {
                    if (hasKwargsUnpack) {
                        errorAtCurrent("positional argument follows keyword argument unpacking");
                        return posCount;
                    }
                    if (hasKeywordArg) {
                        errorAtCurrent("positional argument follows keyword argument");
                        return posCount;
                    }
                    expression();
                    if (posCount == 255) {
                        error("Can't have more than 255 arguments.");
                    }
                    posCount++;
                }
            }
        } while (match(TOKEN_COMMA));
    }
    consume(TOKEN_RPAREN, "Expected ')' after arguments.");

    if (kwCount > 0) {
        emitBytes(OP_BUILD_DICT, kwCount);
    }
    if (outHasVarargs) *outHasVarargs = hasVarargs;
    if (outHasKwargs) *outHasKwargs = hasKwargs;
    return posCount;
}

