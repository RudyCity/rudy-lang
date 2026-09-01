#include "rudy/compiler.h"
#include "rudy/lexer.h"
#include "rudy/memory.h"
#include "rudy/opcode.h"
#include "rudy/table.h"

typedef struct {
    Token current;
    Token previous;
    bool hadError;
    bool panicMode;
} Parser;

typedef enum {
    PREC_NONE,
    PREC_ASSIGNMENT, // = += -= *= /= %=
    PREC_OR,         // or
    PREC_AND,        // and
    PREC_NOT,        // not
    PREC_EQUALITY,   // == != is
    PREC_COMPARISON, // < > <= >= in
    PREC_TERM,       // + -
    PREC_FACTOR,     // * / % @
    PREC_UNARY,      // - not
    PREC_POWER,      // **
    PREC_CALL,       // . () []
    PREC_PRIMARY
} Precedence;

typedef void (*ParseFn)(bool canAssign);

typedef struct {
    ParseFn prefix;
    ParseFn infix;
    Precedence precedence;
} ParseRule;

typedef struct {
    Token name;
    int depth;
    bool isCaptured;
} Local;

typedef struct {
    uint8_t index;
    bool isLocal;
} Upvalue;

typedef enum {
    TYPE_FUNCTION,
    TYPE_INITIALIZER,
    TYPE_METHOD,
    TYPE_SCRIPT
} FunctionType;

typedef struct Loop {
    int start;
    int scopeDepth;
    int breakJumps[64];
    int breakCount;
    int continueJumps[64];
    int continueCount;
    struct Loop* enclosing;
} Loop;

typedef struct ClassCompiler {
    struct ClassCompiler* enclosing;
    bool hasSuperclass;
} ClassCompiler;

typedef struct Compiler {
    struct Compiler* enclosing;
    ObjFunction* function;
    FunctionType type;

    Local locals[UINT8_COUNT];
    int localCount;
    Upvalue upvalues[UINT8_COUNT];
    int scopeDepth;

    Loop* currentLoop;
    ClassCompiler* currentClass;
} Compiler;

static Parser parser;
static Compiler* current = NULL;
static ClassCompiler* currentClass = NULL;

static Chunk* currentChunk(void) {
    return &current->function->chunk;
}

static void errorAt(Token* token, const char* message) {
    if (parser.panicMode) return;
    parser.panicMode = true;

    fprintf(stderr, "[line %d, col %d] Error", token->line, token->column);

    if (token->type == TOKEN_EOF) {
        fprintf(stderr, " at end of file");
    } else if (token->type == TOKEN_ERROR) {
        // Nothing
    } else {
        fprintf(stderr, " at '%.*s'", token->length, token->start);
    }

    fprintf(stderr, ": %s\n", message);
    parser.hadError = true;
}

static void error(const char* message) {
    errorAt(&parser.previous, message);
}

static void errorAtCurrent(const char* message) {
    errorAt(&parser.current, message);
}

static void advance(void) {
    parser.previous = parser.current;

    for (;;) {
        parser.current = scanToken();
        if (parser.current.type != TOKEN_ERROR) break;

        errorAtCurrent(parser.current.start);
    }
}

static void consume(TokenType type, const char* message) {
    if (parser.current.type == type) {
        advance();
        return;
    }

    errorAtCurrent(message);
}

static bool check(TokenType type) {
    return parser.current.type == type;
}

static bool match(TokenType type) {
    if (!check(type)) return false;
    advance();
    return true;
}

static void emitByte(uint8_t byte) {
    writeChunk(currentChunk(), byte, parser.previous.line);
}

static void emitBytes(uint8_t byte1, uint8_t byte2) {
    emitByte(byte1);
    emitByte(byte2);
}

static void emitLoop(int loopStart) {
    emitByte(OP_LOOP);

    int offset = currentChunk()->count - loopStart + 2;
    if (offset > UINT16_MAX) error("Loop body too large.");

    emitByte((offset >> 8) & 0xff);
    emitByte(offset & 0xff);
}

static int emitJump(uint8_t instruction) {
    emitByte(instruction);
    emitByte(0xff);
    emitByte(0xff);
    return currentChunk()->count - 2;
}

static void patchJump(int offset) {
    int jump = currentChunk()->count - offset - 2;

    if (jump > UINT16_MAX) {
        error("Too much code to jump over.");
    }

    currentChunk()->code[offset] = (jump >> 8) & 0xff;
    currentChunk()->code[offset + 1] = jump & 0xff;
}

static void emitReturn(void) {
    if (current->type == TYPE_INITIALIZER) {
        emitBytes(OP_GET_LOCAL, 0); // Return 'self'
    } else {
        emitByte(OP_NONE);
    }
    emitByte(OP_RETURN);
}

static uint8_t makeConstant(Value value) {
    int constant = addConstant(currentChunk(), value);
    if (constant > UINT8_MAX) {
        error("Too many constants in one chunk.");
        return 0;
    }

    return (uint8_t)constant;
}

static void emitConstant(Value value) {
    emitBytes(OP_CONSTANT, makeConstant(value));
}

static void initCompiler(Compiler* compiler, FunctionType type) {
    compiler->enclosing = current;
    compiler->function = NULL;
    compiler->type = type;
    compiler->localCount = 0;
    compiler->scopeDepth = 0;
    compiler->currentLoop = NULL;
    compiler->currentClass = currentClass;
    compiler->function = newFunction();
    current = compiler;

    if (type != TYPE_SCRIPT) {
        current->function->name = copyString(parser.previous.start, parser.previous.length);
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

static ObjFunction* endCompiler(void) {
    emitReturn();
    ObjFunction* function = current->function;

#ifdef DEBUG_PRINT_CODE
    if (!parser.hadError) {
        printf("=== %s ===\n", function->name != NULL ? function->name->chars : "<script>");
    }
#endif

    current = current->enclosing;
    return function;
}

static void beginScope(void) {
    current->scopeDepth++;
}

static void endScope(void) {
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

// Forward declarations
static void expression(void);
static void statement(void);
static void declaration(void);
static void block(void);
static void namedVariable(Token name, bool canAssign);
static ParseRule* getRule(TokenType type);
static void parsePrecedence(Precedence precedence);

static uint8_t identifierConstant(Token* name) {
    return makeConstant(OBJ_VAL(copyString(name->start, name->length)));
}

static bool identifiersEqual(Token* a, Token* b) {
    if (a->length != b->length) return false;
    return memcmp(a->start, b->start, a->length) == 0;
}

static int resolveLocal(Compiler* compiler, Token* name) {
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

static int addUpvalue(Compiler* compiler, uint8_t index, bool isLocal) {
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

static int resolveUpvalue(Compiler* compiler, Token* name) {
    if (compiler->enclosing == NULL) return -1;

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

static void addLocal(Token name) {
    if (current->localCount == UINT8_COUNT) {
        error("Too many local variables in function.");
        return;
    }

    Local* local = &current->locals[current->localCount++];
    local->name = name;
    local->depth = -1;
    local->isCaptured = false;
}

static void declareVariable(Token* name) {
    if (current->scopeDepth == 0) return;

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

static void markInitialized(void) {
    if (current->scopeDepth == 0) return;
    current->locals[current->localCount - 1].depth = current->scopeDepth;
}

static void parseVariable(Token* name, uint8_t* arg, bool* isLocal) {
    declareVariable(name);

    if (current->scopeDepth > 0) {
        *arg = (uint8_t)(current->localCount - 1);
        *isLocal = true;
    } else {
        *arg = identifierConstant(name);
        *isLocal = false;
    }
}

static uint8_t argumentList(void) {
    uint8_t argCount = 0;
    if (!check(TOKEN_RPAREN)) {
        do {
            expression();
            if (argCount == 255) {
                error("Can't have more than 255 arguments.");
            }
            argCount++;
        } while (match(TOKEN_COMMA));
    }
    consume(TOKEN_RPAREN, "Expected ')' after arguments.");
    return argCount;
}

static void binary(bool canAssign) {
    (void)canAssign;
    TokenType operatorType = parser.previous.type;
    ParseRule* rule = getRule(operatorType);

    if (operatorType == TOKEN_STAR_STAR) {
        parsePrecedence((Precedence)(rule->precedence));
    } else {
        parsePrecedence((Precedence)(rule->precedence + 1));
    }

    switch (operatorType) {
        case TOKEN_BANG_EQUAL:    emitByte(OP_NOT_EQUAL); break;
        case TOKEN_EQUAL_EQUAL:   emitByte(OP_EQUAL); break;
        case TOKEN_IS:            emitByte(OP_EQUAL); break;
        case TOKEN_GREATER:       emitByte(OP_GREATER); break;
        case TOKEN_GREATER_EQUAL: emitByte(OP_GREATER_EQUAL); break;
        case TOKEN_LESS: {
            Chunk* chunk = currentChunk();
            if (chunk->count >= 2 && chunk->code[chunk->count - 2] == OP_CONSTANT) {
                uint8_t cIdx = chunk->code[chunk->count - 1];
                Value cVal = chunk->constants.values[cIdx];
                if (IS_INT(cVal) && cVal.as.integer == 2) {
                    chunk->count -= 2;
                    emitByte(OP_LESS_INT_2);
                    break;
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
                    break;
                }
            }
            emitByte(OP_LESS_EQUAL);
            break;
        }
        case TOKEN_PLUS: {
            Chunk* chunk = currentChunk();
            if (chunk->count >= 2 && chunk->code[chunk->count - 2] == OP_CONSTANT) {
                uint8_t cIdx = chunk->code[chunk->count - 1];
                Value cVal = chunk->constants.values[cIdx];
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
                Value cVal = chunk->constants.values[cIdx];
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
        case TOKEN_PERCENT:       emitByte(OP_MODULO); break;
        case TOKEN_STAR_STAR:     emitByte(OP_POWER); break;
        case TOKEN_AT:            emitByte(OP_MATMUL); break;
        case TOKEN_IN:            emitByte(OP_IN); break;
        default: return;
    }
}

static void call(bool canAssign) {
    (void)canAssign;
    uint8_t argCount = argumentList();
    if (argCount == 0) {
        emitByte(OP_CALL_0);
    } else if (argCount == 1) {
        emitByte(OP_CALL_1);
    } else if (argCount == 2) {
        emitByte(OP_CALL_2);
    } else {
        emitBytes(OP_CALL, argCount);
    }
}

static void dot(bool canAssign) {
    if (parser.current.type == TOKEN_IDENTIFIER || (parser.current.type >= TOKEN_AND && parser.current.type <= TOKEN_YIELD)) {
        advance();
    } else {
        consume(TOKEN_IDENTIFIER, "Expected property or method name after '.'.");
    }
    uint8_t name = identifierConstant(&parser.previous);

    if (canAssign && match(TOKEN_EQUAL)) {
        expression();
        emitBytes(OP_SET_PROPERTY, name);
    } else if (match(TOKEN_LPAREN)) {
        uint8_t argCount = argumentList();
        emitBytes(OP_INVOKE, name);
        emitByte(argCount);
    } else {
        emitBytes(OP_GET_PROPERTY, name);
    }
}

static void safeDot(bool canAssign) {
    (void)canAssign;
    if (parser.current.type == TOKEN_IDENTIFIER || (parser.current.type >= TOKEN_AND && parser.current.type <= TOKEN_YIELD)) {
        advance();
    } else {
        consume(TOKEN_IDENTIFIER, "Expected property name after '?.'.");
    }
    uint8_t name = identifierConstant(&parser.previous);
    emitBytes(OP_SAFE_GET_PROPERTY, name);
}

static void nullCoalesce(bool canAssign) {
    (void)canAssign;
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

static void pipeOp(bool canAssign) {
    (void)canAssign;
    consume(TOKEN_IDENTIFIER, "Expected function name after '|>'.");
    Token funcTok = parser.previous;
    namedVariable(funcTok, false);
    emitByte(OP_SWAP);
    emitBytes(OP_CALL, 1);
}

static void subscript(bool canAssign) {
    bool isSlice = false;

    if (match(TOKEN_COLON)) {
        isSlice = true;
        emitConstant(NONE_VAL);
        if (check(TOKEN_RBRACKET)) {
            emitConstant(NONE_VAL);
        } else {
            expression();
        }
    } else {
        expression();
        if (match(TOKEN_COLON)) {
            isSlice = true;
            if (check(TOKEN_RBRACKET)) {
                emitConstant(NONE_VAL);
            } else {
                expression();
            }
        }
    }

    consume(TOKEN_RBRACKET, "Expected ']' after index/slice.");

    if (isSlice) {
        emitByte(OP_SLICE);
    } else if (canAssign && match(TOKEN_EQUAL)) {
        expression();
        emitByte(OP_SET_INDEX);
    } else {
        emitByte(OP_GET_INDEX);
    }
}

static void literal(bool canAssign) {
    (void)canAssign;
    switch (parser.previous.type) {
        case TOKEN_FALSE: emitByte(OP_FALSE); break;
        case TOKEN_NONE:  emitByte(OP_NONE); break;
        case TOKEN_TRUE:  emitByte(OP_TRUE); break;
        default: return;
    }
}

static void grouping(bool canAssign) {
    (void)canAssign;
    expression();
    consume(TOKEN_RPAREN, "Expected ')' after expression.");
}

static void number(bool canAssign) {
    (void)canAssign;
    if (parser.previous.type == TOKEN_INT) {
        int64_t value = (int64_t)strtoll(parser.previous.start, NULL, 0);
        emitConstant(INT_VAL(value));
    } else {
        double value = strtod(parser.previous.start, NULL);
        emitConstant(FLOAT_VAL(value));
    }
}

static void string(bool canAssign) {
    (void)canAssign;
    const char* raw = parser.previous.start;
    int rawLen = parser.previous.length;

    bool isRaw = (raw[0] == 'r' || raw[0] == 'R');
    int offset = isRaw ? 1 : 0;
    raw += offset;
    rawLen -= offset;

    int quoteLen = 1;
    if (rawLen >= 6 && (raw[0] == raw[1] && raw[1] == raw[2])) {
        quoteLen = 3;
    }

    const char* content = raw + quoteLen;
    int contentLen = rawLen - 2 * quoteLen;

    char* buffer = ALLOCATE(char, contentLen + 1);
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
                case '"': buffer[outLen++] = '"'; break;
                case '0': buffer[outLen++] = '\0'; break;
                default: buffer[outLen++] = content[i]; break;
            }
        } else {
            buffer[outLen++] = content[i];
        }
    }
    buffer[outLen] = '\0';

    emitConstant(OBJ_VAL(takeString(buffer, outLen)));
}

// F-String Compiler: f"Hello {name}, 2 + 2 = {2 + 2}"
static void fstring(bool canAssign) {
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

            char* exprStr = ALLOCATE(char, exprLen + 1);
            memcpy(exprStr, content + exprStart, exprLen);
            exprStr[exprLen] = '\0';

            // Push 'str' function
            Token strTok = {.start = "str", .length = 3};
            uint8_t strConst = identifierConstant(&strTok);
            emitBytes(OP_GET_GLOBAL, strConst);

            // Compile the expression in a sub-compiler context
            Lexer savedLexer = lexer;
            Token savedPrev = parser.previous;
            Token savedCurr = parser.current;

            initLexer(exprStr);
            parser.current = scanToken();
            expression();

            lexer = savedLexer;
            parser.previous = savedPrev;
            parser.current = savedCurr;

            // Call str(expr) -> returns string value
            emitBytes(OP_CALL, 1);

            FREE_ARRAY(char, exprStr, exprLen + 1);

            partCount++;
            if (partCount > 1) {
                emitByte(OP_ADD);
            }
        } else {
            // Collect literal string chunk
            int chunkStart = i;
            while (i < contentLen && content[i] != '{') {
                if (content[i] == '\\' && i + 1 < contentLen) i++;
                i++;
            }
            int chunkLen = i - chunkStart;

            char* chunk = ALLOCATE(char, chunkLen + 1);
            int out = 0;
            for (int k = chunkStart; k < chunkStart + chunkLen; k++) {
                if (content[k] == '\\' && k + 1 < chunkStart + chunkLen) {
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
                } else {
                    chunk[out++] = content[k];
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

    if (partCount == 0) {
        emitConstant(OBJ_VAL(copyString("", 0)));
    }
}

// List & List Comprehension: [1, 2] or [x * 2 for x in nums]
static void listLiteral(bool canAssign) {
    (void)canAssign;

    if (check(TOKEN_RBRACKET)) {
        advance();
        emitBytes(OP_BUILD_LIST, 0);
        return;
    }

    // Lookahead to check if this is a list comprehension [expr for var in seq]
    Lexer savedLex = lexer;
    Token savedCurr = parser.current;
    Token savedPrev = parser.previous;

    bool isComprehension = false;
    int depth = 0;
    Token tok;
    while ((tok = scanToken()).type != TOKEN_EOF) {
        if (tok.type == TOKEN_LBRACKET) depth++;
        else if (tok.type == TOKEN_RBRACKET) {
            if (depth == 0) break;
            depth--;
        } else if (tok.type == TOKEN_FOR && depth == 0) {
            isComprehension = true;
            break;
        }
    }

    // Restore lexer state
    lexer = savedLex;
    parser.current = savedCurr;
    parser.previous = savedPrev;

    if (!isComprehension) {
        // Standard list literal: [elem1, elem2, ...]
        int count = 0;
        if (!check(TOKEN_RBRACKET)) {
            do {
                if (check(TOKEN_RBRACKET)) break;
                expression();
                count++;
            } while (match(TOKEN_COMMA));
        }
        consume(TOKEN_RBRACKET, "Expected ']' after list elements.");
        emitBytes(OP_BUILD_LIST, (uint8_t)count);
        return;
    }

    // List Comprehension: [expr for var in seq] or [expr for var in seq if cond]
    const char* exprStart = parser.current.start;
    while (!check(TOKEN_FOR) && !check(TOKEN_EOF)) {
        advance();
    }
    const char* exprEnd = parser.previous.start + parser.previous.length;
    int exprLen = (int)(exprEnd - exprStart);

    consume(TOKEN_FOR, "Expected 'for' in list comprehension.");
    consume(TOKEN_IDENTIFIER, "Expected variable name after 'for'.");
    Token varName = parser.previous;

    consume(TOKEN_IN, "Expected 'in' after comprehension variable.");

    beginScope();

    // 1. Target list on stack: slot [list]
    emitBytes(OP_BUILD_LIST, 0);
    addLocal((Token){.start = "", .length = 0});
    markInitialized();
    int listSlot = current->localCount - 1;

    // 2. Evaluate sequence expression -> stored in hidden slot (seq)
    expression();
    addLocal((Token){.start = "", .length = 0});
    markInitialized();
    int seqSlot = current->localCount - 1;

    // 3. Hidden index counter = 0
    emitConstant(INT_VAL(0));
    addLocal((Token){.start = "", .length = 0});
    markInitialized();
    int idxSlot = current->localCount - 1;

    // 4. User variable = None
    emitByte(OP_NONE);
    addLocal(varName);
    markInitialized();
    int varSlot = current->localCount - 1;

    // M4: Capture optional 'if' filter expression text before consuming ']'
    const char* filterStart = NULL;
    int filterLen = 0;
    bool hasFilter = false;
    if (match(TOKEN_IF)) {
        // Capture tokens until ']'
        filterStart = parser.current.start;
        int filterDepth = 0;
        while (!check(TOKEN_EOF)) {
            if (check(TOKEN_LBRACKET)) filterDepth++;
            else if (check(TOKEN_RBRACKET)) {
                if (filterDepth == 0) break;
                filterDepth--;
            }
            advance();
        }
        filterLen = (int)(parser.previous.start + parser.previous.length - filterStart);
        hasFilter = (filterLen > 0);
    }

    consume(TOKEN_RBRACKET, "Expected ']' after list comprehension.");

    // Loop header
    int loopStart = currentChunk()->count;

    // Condition: idx < len(seq)
    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
    Token lenTok = {.start = "len", .length = 3};
    emitBytes(OP_CALL_METHOD, identifierConstant(&lenTok));
    emitByte(0);
    emitByte(OP_LESS);

    int exitJump = emitJump(OP_JUMP_IF_FALSE);
    emitByte(OP_POP);

    // Assign seq[idx] to var
    emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitByte(OP_GET_INDEX);
    emitBytes(OP_SET_LOCAL, (uint8_t)varSlot);
    emitByte(OP_POP);

    // M4: Evaluate filter condition (if present); skip append if false
    int filterJump = -1;
    if (hasFilter) {
        char* filterStr = ALLOCATE(char, filterLen + 1);
        memcpy(filterStr, filterStart, filterLen);
        filterStr[filterLen] = '\0';

        Lexer filtLex = lexer;
        Token filtPrev = parser.previous;
        Token filtCurr = parser.current;

        initLexer(filterStr);
        parser.current = scanToken();
        expression();

        lexer = filtLex;
        parser.previous = filtPrev;
        parser.current = filtCurr;

        FREE_ARRAY(char, filterStr, filterLen + 1);

        filterJump = emitJump(OP_JUMP_IF_FALSE);
        emitByte(OP_POP); // pop condition (true path)
    }

    // Push list for append
    emitBytes(OP_GET_LOCAL, (uint8_t)listSlot);

    // Sub-lexer compile expression
    char* exprStr = ALLOCATE(char, exprLen + 1);
    memcpy(exprStr, exprStart, exprLen);
    exprStr[exprLen] = '\0';

    Lexer innerLex = lexer;
    Token innerPrev = parser.previous;
    Token innerCurr = parser.current;

    initLexer(exprStr);
    parser.current = scanToken();
    expression();

    lexer = innerLex;
    parser.previous = innerPrev;
    parser.current = innerCurr;

    FREE_ARRAY(char, exprStr, exprLen + 1);

    // Append evaluated expr to list: list.append(expr)
    Token appendTok = {.start = "append", .length = 6};
    emitBytes(OP_CALL_METHOD, identifierConstant(&appendTok));
    emitByte(1);
    emitByte(OP_POP);

    // Patch the filter skip jump (false path: pop condition, skip append)
    if (filterJump != -1) {
        int skipAppend = emitJump(OP_JUMP);
        patchJump(filterJump);
        emitByte(OP_POP); // pop condition (false path)
        patchJump(skipAppend);
    }

    // Increment index: idx += 1
    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitConstant(INT_VAL(1));
    emitByte(OP_ADD);
    emitBytes(OP_SET_LOCAL, (uint8_t)idxSlot);
    emitByte(OP_POP);

    emitLoop(loopStart);

    patchJump(exitJump);
    emitByte(OP_POP);

    // Result list is left on stack
    emitBytes(OP_GET_LOCAL, (uint8_t)listSlot);
    endScope();
}

// Dict & Dict Comprehension: {'a': 1}
static void dictLiteral(bool canAssign) {
    (void)canAssign;
    int count = 0;
    if (!check(TOKEN_RBRACE)) {
        do {
            if (check(TOKEN_RBRACE)) break;
            expression(); // key
            consume(TOKEN_COLON, "Expected ':' after dictionary key.");
            expression(); // value
            count++;
        } while (match(TOKEN_COMMA));
    }
    consume(TOKEN_RBRACE, "Expected '}' after dictionary entries.");
    emitBytes(OP_BUILD_DICT, (uint8_t)count);
}

static void namedVariable(Token name, bool canAssign) {
    uint8_t getOp, setOp;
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
        setOp = OP_SET_GLOBAL;
    }

    if (canAssign && match(TOKEN_EQUAL)) {
        expression();
        if (setOp == OP_SET_LOCAL && arg >= 0 && arg <= 7) {
            emitByte((uint8_t)(OP_SET_LOCAL_0 + arg));
        } else {
            emitBytes(setOp, (uint8_t)arg);
        }
    } else if (canAssign && match(TOKEN_PLUS_EQUAL)) {
        if (getOp == OP_GET_LOCAL && check(TOKEN_INT) && parser.current.length == 1 && parser.current.start[0] == '1') {
            advance();
            emitBytes(OP_INCR_LOCAL, (uint8_t)arg);
        } else {
            if (getOp == OP_GET_LOCAL && arg >= 0 && arg <= 7) {
                emitByte((uint8_t)(OP_GET_LOCAL_0 + arg));
            } else {
                emitBytes(getOp, (uint8_t)arg);
            }
            expression();
            emitByte(OP_ADD);
            if (setOp == OP_SET_LOCAL && arg >= 0 && arg <= 7) {
                emitByte((uint8_t)(OP_SET_LOCAL_0 + arg));
            } else {
                emitBytes(setOp, (uint8_t)arg);
            }
        }
    } else if (canAssign && match(TOKEN_MINUS_EQUAL)) {
        if (getOp == OP_GET_LOCAL && check(TOKEN_INT) && parser.current.length == 1 && parser.current.start[0] == '1') {
            advance();
            emitBytes(OP_DECR_LOCAL, (uint8_t)arg);
        } else {
            if (getOp == OP_GET_LOCAL && arg >= 0 && arg <= 7) {
                emitByte((uint8_t)(OP_GET_LOCAL_0 + arg));
            } else {
                emitBytes(getOp, (uint8_t)arg);
            }
            expression();
            emitByte(OP_SUBTRACT);
            if (setOp == OP_SET_LOCAL && arg >= 0 && arg <= 7) {
                emitByte((uint8_t)(OP_SET_LOCAL_0 + arg));
            } else {
                emitBytes(setOp, (uint8_t)arg);
            }
        }
    } else if (canAssign && match(TOKEN_STAR_EQUAL)) {
        if (getOp == OP_GET_LOCAL && arg >= 0 && arg <= 7) {
            emitByte((uint8_t)(OP_GET_LOCAL_0 + arg));
        } else {
            emitBytes(getOp, (uint8_t)arg);
        }
        expression();
        emitByte(OP_MULTIPLY);
        if (setOp == OP_SET_LOCAL && arg >= 0 && arg <= 7) {
            emitByte((uint8_t)(OP_SET_LOCAL_0 + arg));
        } else {
            emitBytes(setOp, (uint8_t)arg);
        }
    } else if (canAssign && match(TOKEN_SLASH_EQUAL)) {
        if (getOp == OP_GET_LOCAL && arg >= 0 && arg <= 7) {
            emitByte((uint8_t)(OP_GET_LOCAL_0 + arg));
        } else {
            emitBytes(getOp, (uint8_t)arg);
        }
        expression();
        emitByte(OP_DIVIDE);
        if (setOp == OP_SET_LOCAL && arg >= 0 && arg <= 7) {
            emitByte((uint8_t)(OP_SET_LOCAL_0 + arg));
        } else {
            emitBytes(setOp, (uint8_t)arg);
        }
    } else if (canAssign && match(TOKEN_PERCENT_EQUAL)) {
        if (getOp == OP_GET_LOCAL && arg >= 0 && arg <= 7) {
            emitByte((uint8_t)(OP_GET_LOCAL_0 + arg));
        } else {
            emitBytes(getOp, (uint8_t)arg);
        }
        expression();
        emitByte(OP_MODULO);
        if (setOp == OP_SET_LOCAL && arg >= 0 && arg <= 7) {
            emitByte((uint8_t)(OP_SET_LOCAL_0 + arg));
        } else {
            emitBytes(setOp, (uint8_t)arg);
        }
    } else {
        if (getOp == OP_GET_LOCAL && arg >= 0 && arg <= 7) {
            emitByte((uint8_t)(OP_GET_LOCAL_0 + arg));
        } else {
            emitBytes(getOp, (uint8_t)arg);
        }
    }
}

static void variable(bool canAssign) {
    namedVariable(parser.previous, canAssign);
}

static void super_(bool canAssign) {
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
    uint8_t name = identifierConstant(&parser.previous);

    // Push self and superclass
    namedVariable((Token){.start = "self", .length = 4}, false);

    if (match(TOKEN_LPAREN)) {
        uint8_t argCount = argumentList();
        namedVariable((Token){.start = "super", .length = 5}, false);
        emitBytes(OP_SUPER_INVOKE, name);
        emitByte(argCount);
    } else {
        namedVariable((Token){.start = "super", .length = 5}, false);
        emitBytes(OP_GET_SUPER, name);
    }
}

static void unary(bool canAssign) {
    (void)canAssign;
    TokenType operatorType = parser.previous.type;

    parsePrecedence(PREC_UNARY);

    switch (operatorType) {
        case TOKEN_NOT:   emitByte(OP_NOT); break;
        case TOKEN_MINUS: emitByte(OP_NEGATE); break;
        case TOKEN_PLUS:  break;
        default: return;
    }
}

static void and_(bool canAssign) {
    (void)canAssign;
    int endJump = emitJump(OP_JUMP_IF_FALSE);

    emitByte(OP_POP);
    parsePrecedence(PREC_AND);

    patchJump(endJump);
}

static void or_(bool canAssign) {
    (void)canAssign;
    int elseJump = emitJump(OP_JUMP_IF_TRUE);

    emitByte(OP_POP);
    parsePrecedence(PREC_OR);

    patchJump(elseJump);
}

static void lambdaExpression(bool canAssign) {
    (void)canAssign;
    Compiler compiler;
    initCompiler(&compiler, TYPE_FUNCTION);
    beginScope();

    if (!check(TOKEN_COLON)) {
        do {
            consume(TOKEN_IDENTIFIER, "Expected parameter name in lambda.");
            current->function->arity++;
            if (current->function->arity > 255) {
                errorAtCurrent("Can't have more than 255 parameters.");
            }
            declareVariable(&parser.previous);
            markInitialized();
        } while (match(TOKEN_COMMA));
    }
    consume(TOKEN_COLON, "Expected ':' after lambda parameters.");

    expression();
    emitByte(OP_RETURN);

    ObjFunction* fn = endCompiler();
    emitBytes(OP_CLOSURE, makeConstant(OBJ_VAL(fn)));

    for (int i = 0; i < fn->upvalueCount; i++) {
        emitByte(compiler.upvalues[i].isLocal ? 1 : 0);
        emitByte(compiler.upvalues[i].index);
    }
}

static void awaitExpression(bool canAssign) {
    (void)canAssign;
    parsePrecedence(PREC_UNARY);
    emitByte(OP_AWAIT);
}

ParseRule rules[] = {
    [TOKEN_LPAREN]        = {grouping, call,   PREC_CALL},
    [TOKEN_RPAREN]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_LBRACKET]      = {listLiteral, subscript, PREC_CALL},
    [TOKEN_RBRACKET]      = {NULL,     NULL,   PREC_NONE},
    [TOKEN_LBRACE]        = {dictLiteral, NULL, PREC_NONE},
    [TOKEN_RBRACE]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_COMMA]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_DOT]           = {NULL,     dot,    PREC_CALL},
    [TOKEN_COLON]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_SEMICOLON]     = {NULL,     NULL,   PREC_NONE},
    [TOKEN_PLUS]          = {unary,    binary, PREC_TERM},
    [TOKEN_MINUS]         = {unary,    binary, PREC_TERM},
    [TOKEN_STAR]          = {NULL,     binary, PREC_FACTOR},
    [TOKEN_SLASH]         = {NULL,     binary, PREC_FACTOR},
    [TOKEN_PERCENT]       = {NULL,     binary, PREC_FACTOR},
    [TOKEN_STAR_STAR]     = {NULL,     binary, PREC_POWER},
    [TOKEN_AT]            = {NULL,     binary, PREC_FACTOR},
    [TOKEN_BANG_EQUAL]    = {NULL,     binary, PREC_EQUALITY},
    [TOKEN_EQUAL]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_EQUAL_EQUAL]   = {NULL,     binary, PREC_EQUALITY},
    [TOKEN_GREATER]       = {NULL,     binary, PREC_COMPARISON},
    [TOKEN_GREATER_EQUAL] = {NULL,     binary, PREC_COMPARISON},
    [TOKEN_LESS]          = {NULL,     binary, PREC_COMPARISON},
    [TOKEN_LESS_EQUAL]    = {NULL,     binary, PREC_COMPARISON},
    [TOKEN_PLUS_EQUAL]    = {NULL,     NULL,   PREC_NONE},
    [TOKEN_MINUS_EQUAL]   = {NULL,     NULL,   PREC_NONE},
    [TOKEN_STAR_EQUAL]    = {NULL,     NULL,   PREC_NONE},
    [TOKEN_SLASH_EQUAL]   = {NULL,     NULL,   PREC_NONE},
    [TOKEN_PERCENT_EQUAL] = {NULL,     NULL,   PREC_NONE},
    [TOKEN_IDENTIFIER]    = {variable, NULL,   PREC_NONE},
    [TOKEN_STRING]        = {string,   NULL,   PREC_NONE},
    [TOKEN_FSTRING]       = {fstring,  NULL,   PREC_NONE},
    [TOKEN_INT]           = {number,   NULL,   PREC_NONE},
    [TOKEN_FLOAT]         = {number,   NULL,   PREC_NONE},
    [TOKEN_AND]           = {NULL,     and_,   PREC_AND},
    [TOKEN_AS]            = {NULL,     NULL,   PREC_NONE},
    [TOKEN_ASYNC]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_AWAIT]         = {awaitExpression, NULL, PREC_UNARY},
    [TOKEN_BREAK]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_CASE]          = {NULL,     NULL,   PREC_NONE},
    [TOKEN_CLASS]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_CONTINUE]      = {NULL,     NULL,   PREC_NONE},
    [TOKEN_DEF]           = {NULL,     NULL,   PREC_NONE},
    [TOKEN_ELIF]          = {NULL,     NULL,   PREC_NONE},
    [TOKEN_ELSE]          = {NULL,     NULL,   PREC_NONE},
    [TOKEN_ENUM]          = {NULL,     NULL,   PREC_NONE},
    [TOKEN_EXCEPT]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_FALSE]         = {literal,  NULL,   PREC_NONE},
    [TOKEN_FINALLY]       = {NULL,     NULL,   PREC_NONE},
    [TOKEN_FOR]           = {NULL,     NULL,   PREC_NONE},
    [TOKEN_FROM]          = {NULL,     NULL,   PREC_NONE},
    [TOKEN_GLOBAL]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_IF]            = {NULL,     NULL,   PREC_NONE},
    [TOKEN_IMPORT]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_IN]            = {NULL,     binary, PREC_COMPARISON},
    [TOKEN_IS]            = {NULL,     binary, PREC_EQUALITY},
    [TOKEN_LAMBDA]        = {lambdaExpression, NULL, PREC_NONE},
    [TOKEN_MATCH]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_NONE]          = {literal,  NULL,   PREC_NONE},
    [TOKEN_NOT]           = {unary,    NULL,   PREC_UNARY},
    [TOKEN_OR]            = {NULL,     or_,    PREC_OR},
    [TOKEN_PASS]          = {NULL,     NULL,   PREC_NONE},
    [TOKEN_RAISE]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_RECORD]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_RETURN]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_SUPER]         = {super_,   NULL,   PREC_NONE},
    [TOKEN_TRUE]          = {literal,  NULL,   PREC_NONE},
    [TOKEN_TRY]           = {NULL,     NULL,   PREC_NONE},
    [TOKEN_WHILE]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_WITH]          = {NULL,     NULL,   PREC_NONE},
    [TOKEN_YIELD]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_NEWLINE]       = {NULL,     NULL,   PREC_NONE},
    [TOKEN_INDENT]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_DEDENT]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_ARROW]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_QUESTION_DOT]  = {NULL,     safeDot, PREC_CALL},
    [TOKEN_QUESTION_QUESTION] = {NULL, nullCoalesce, PREC_OR},
    [TOKEN_PIPE_GREATER]  = {NULL,     pipeOp, PREC_ASSIGNMENT},
    [TOKEN_ERROR]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_EOF]           = {NULL,     NULL,   PREC_NONE},
    [TOKEN_COMMENT]       = {NULL,     NULL,   PREC_NONE},  // v7.7.0: never seen by compiler (emitComments=false)
};

static ParseRule* getRule(TokenType type) {
    return &rules[type];
}

static void parsePrecedence(Precedence precedence) {
    advance();
    ParseFn prefixRule = getRule(parser.previous.type)->prefix;
    if (prefixRule == NULL) {
        error("Expected expression.");
        return;
    }

    bool canAssign = precedence <= PREC_ASSIGNMENT;
    prefixRule(canAssign);

    while (precedence <= getRule(parser.current.type)->precedence) {
        advance();
        ParseFn infixRule = getRule(parser.previous.type)->infix;
        infixRule(canAssign);
    }

    if (canAssign && (match(TOKEN_EQUAL) || match(TOKEN_PLUS_EQUAL) || match(TOKEN_MINUS_EQUAL))) {
        error("Invalid assignment target.");
    }
}

static void expression(void) {
    parsePrecedence(PREC_ASSIGNMENT);
}

static void block(void) {
    if (match(TOKEN_NEWLINE)) {
        consume(TOKEN_INDENT, "Expected indented block after ':'.");
        while (!check(TOKEN_DEDENT) && !check(TOKEN_EOF)) {
            declaration();
        }
        consume(TOKEN_DEDENT, "Expected unindent after block.");
    } else {
        statement();
    }
}

static void function(FunctionType type) {
    Compiler compiler;
    initCompiler(&compiler, type);
    beginScope();

    consume(TOKEN_LPAREN, "Expected '(' after function name.");
    if (!check(TOKEN_RPAREN)) {
        bool isFirst = true;
        do {
            consume(TOKEN_IDENTIFIER, "Expected parameter name.");
            Token paramName = parser.previous;

            // Optional type hint: param: type or param: list[int]
            if (match(TOKEN_COLON)) {
                consume(TOKEN_IDENTIFIER, "Expected type after ':'.");
                if (match(TOKEN_LBRACKET)) {
                    while (!check(TOKEN_RBRACKET) && !check(TOKEN_EOF)) {
                        advance();
                    }
                    consume(TOKEN_RBRACKET, "Expected ']' after generic type.");
                }
            }

            if (isFirst && (type == TYPE_METHOD || type == TYPE_INITIALIZER)) {
                current->locals[0].name = paramName;
                isFirst = false;
                continue;
            }
            isFirst = false;

            current->function->arity++;
            if (current->function->arity > 255) {
                errorAtCurrent("Can't have more than 255 parameters.");
            }
            declareVariable(&paramName);
            markInitialized();
        } while (match(TOKEN_COMMA));
    }
    consume(TOKEN_RPAREN, "Expected ')' after parameters.");

    // Optional return type annotation: -> int or -> list[str]
    if (match(TOKEN_ARROW)) {
        consume(TOKEN_IDENTIFIER, "Expected return type after '->'.");
        if (match(TOKEN_LBRACKET)) {
            while (!check(TOKEN_RBRACKET) && !check(TOKEN_EOF)) {
                advance();
            }
            consume(TOKEN_RBRACKET, "Expected ']' after generic return type.");
        }
    }

    consume(TOKEN_COLON, "Expected ':' before function body.");

    block();

    ObjFunction* function = endCompiler();
    emitBytes(OP_CLOSURE, makeConstant(OBJ_VAL(function)));

    for (int i = 0; i < function->upvalueCount; i++) {
        emitByte(compiler.upvalues[i].isLocal ? 1 : 0);
        emitByte(compiler.upvalues[i].index);
    }
}

static void method(void) {
    consume(TOKEN_IDENTIFIER, "Expected method name.");
    uint8_t constant = identifierConstant(&parser.previous);

    FunctionType type = TYPE_METHOD;
    if (parser.previous.length == 8 && memcmp(parser.previous.start, "__init__", 8) == 0) {
        type = TYPE_INITIALIZER;
    }

    function(type);
    emitBytes(OP_METHOD, constant);
}

static void classDeclaration(void) {
    consume(TOKEN_IDENTIFIER, "Expected class name.");
    Token className = parser.previous;
    uint8_t nameConstant = identifierConstant(&className);
    declareVariable(&className);

    emitBytes(OP_CLASS, nameConstant);
    if (current->scopeDepth > 0) {
        markInitialized();
    } else {
        emitBytes(OP_DEFINE_GLOBAL, nameConstant);
        namedVariable(className, false);
    }

    ClassCompiler classCompiler;
    classCompiler.hasSuperclass = false;
    classCompiler.enclosing = currentClass;
    currentClass = &classCompiler;

    // Inheritance: class Dog(Animal):
    if (match(TOKEN_LPAREN)) {
        consume(TOKEN_IDENTIFIER, "Expected superclass name.");
        variable(false);

        if (identifiersEqual(&className, &parser.previous)) {
            error("A class can't inherit from itself.");
        }

        beginScope();
        addLocal((Token){.start = "super", .length = 5});
        markInitialized();

        namedVariable(className, false);
        emitByte(OP_INHERIT);
        classCompiler.hasSuperclass = true;

        consume(TOKEN_RPAREN, "Expected ')' after superclass.");
    }

    namedVariable(className, false);
    consume(TOKEN_COLON, "Expected ':' after class declaration.");

    // Class body block
    if (match(TOKEN_NEWLINE)) {
        consume(TOKEN_INDENT, "Expected indented block for class body.");
        while (!check(TOKEN_DEDENT) && !check(TOKEN_EOF)) {
            if (match(TOKEN_DEF)) {
                method();
            } else if (match(TOKEN_PASS)) {
                match(TOKEN_NEWLINE);
            } else {
                error("Only method definitions are allowed in class body.");
                break;
            }
        }
        consume(TOKEN_DEDENT, "Expected unindent after class body.");
    } else {
        if (match(TOKEN_PASS)) {
            // Empty class
        } else {
            error("Expected class body.");
        }
    }

    emitByte(OP_POP); // Pop the top Dog

    if (classCompiler.hasSuperclass) {
        endScope();
    }

    emitByte(OP_POP); // Pop the original Dog

    currentClass = currentClass->enclosing;
}

static void defDeclaration(void) {
    consume(TOKEN_IDENTIFIER, "Expected function name.");
    Token funcName = parser.previous;

    uint8_t global = 0;
    bool isLocal = false;
    parseVariable(&funcName, &global, &isLocal);

    if (isLocal) {
        markInitialized();
    }

    function(TYPE_FUNCTION);

    if (!isLocal) {
        emitBytes(OP_DEFINE_GLOBAL, global);
    }
}

static void recordDeclaration(void) {
    consume(TOKEN_IDENTIFIER, "Expected record name.");
    Token recordName = parser.previous;
    uint8_t nameConstant = identifierConstant(&recordName);
    declareVariable(&recordName);

    consume(TOKEN_LPAREN, "Expected '(' after record name.");

    int fieldCount = 0;
    uint8_t fieldConstants[256];

    if (!check(TOKEN_RPAREN)) {
        do {
            consume(TOKEN_IDENTIFIER, "Expected field name.");
            Token fieldTok = parser.previous;
            if (fieldCount >= 255) {
                error("Cannot have more than 255 fields in a record.");
            }
            // Optional type hint on record field: x: int
            if (match(TOKEN_COLON)) {
                consume(TOKEN_IDENTIFIER, "Expected type after ':'.");
                if (match(TOKEN_LBRACKET)) {
                    while (!check(TOKEN_RBRACKET) && !check(TOKEN_EOF)) {
                        advance();
                    }
                    consume(TOKEN_RBRACKET, "Expected ']' after generic type.");
                }
            }
            fieldConstants[fieldCount++] = identifierConstant(&fieldTok);
        } while (match(TOKEN_COMMA));
    }
    consume(TOKEN_RPAREN, "Expected ')' after record fields.");
    if (match(TOKEN_NEWLINE)) {}

    emitBytes(OP_RECORD_DEF, nameConstant);
    emitByte((uint8_t)fieldCount);
    for (int i = 0; i < fieldCount; i++) {
        emitByte(fieldConstants[i]);
    }

    if (current->scopeDepth > 0) {
        markInitialized();
    } else {
        emitBytes(OP_DEFINE_GLOBAL, nameConstant);
    }
}

static void enumDeclaration(void) {
    consume(TOKEN_IDENTIFIER, "Expected enum name.");
    Token enumName = parser.previous;
    uint8_t nameConstant = identifierConstant(&enumName);
    declareVariable(&enumName);

    consume(TOKEN_COLON, "Expected ':' after enum name.");

    int memberCount = 0;
    uint8_t memberConstants[256];

    if (match(TOKEN_NEWLINE)) {
        consume(TOKEN_INDENT, "Expected indented block for enum body.");
        while (!check(TOKEN_DEDENT) && !check(TOKEN_EOF)) {
            consume(TOKEN_IDENTIFIER, "Expected enum member name.");
            if (memberCount >= 255) {
                error("Cannot have more than 255 members in an enum.");
            }
            memberConstants[memberCount++] = identifierConstant(&parser.previous);
            match(TOKEN_COMMA);
            while (match(TOKEN_NEWLINE));
        }
        consume(TOKEN_DEDENT, "Expected unindent after enum body.");
    } else {
        do {
            consume(TOKEN_IDENTIFIER, "Expected enum member name.");
            if (memberCount >= 255) {
                error("Cannot have more than 255 members in an enum.");
            }
            memberConstants[memberCount++] = identifierConstant(&parser.previous);
        } while (match(TOKEN_COMMA));
        if (match(TOKEN_NEWLINE)) {}
    }

    emitBytes(OP_ENUM_DEF, nameConstant);
    emitByte((uint8_t)memberCount);
    for (int i = 0; i < memberCount; i++) {
        emitByte(memberConstants[i]);
    }

    if (current->scopeDepth > 0) {
        markInitialized();
    } else {
        emitBytes(OP_DEFINE_GLOBAL, nameConstant);
    }
}

static void expressionStatement(void) {
    expression();

    emitByte(OP_POP);
    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        match(TOKEN_NEWLINE);
    }
}

static void forStatement(void) {
    consume(TOKEN_IDENTIFIER, "Expected loop variable name after 'for'.");
    Token varName = parser.previous;

    consume(TOKEN_IN, "Expected 'in' after for loop variable.");

    // Fast-path: optimize `for var in range(...)` into pure in-place numeric loop without allocating list
    if (check(TOKEN_IDENTIFIER) && parser.current.length == 5 &&
        memcmp(parser.current.start, "range", 5) == 0) {
        advance(); // consume 'range'
        consume(TOKEN_LPAREN, "Expected '(' after 'range'.");

        beginScope();

        expression(); // evaluate first argument
        int argCount = 1;
        int startSlot = -1;
        int stopSlot = -1;
        int stepSlot = -1;

        if (match(TOKEN_COMMA)) {
            // First argument was `start`
            Token hiddenStart = {.start = "", .length = 0, .line = varName.line, .column = varName.column};
            addLocal(hiddenStart);
            markInitialized();
            startSlot = current->localCount - 1;

            expression(); // evaluate second argument: `stop`
            argCount = 2;

            if (match(TOKEN_COMMA)) {
                // Second argument was `stop`
                Token hiddenStop = {.start = "", .length = 0, .line = varName.line, .column = varName.column};
                addLocal(hiddenStop);
                markInitialized();
                stopSlot = current->localCount - 1;

                expression(); // evaluate third argument: `step`
                argCount = 3;

                Token hiddenStep = {.start = "", .length = 0, .line = varName.line, .column = varName.column};
                addLocal(hiddenStep);
                markInitialized();
                stepSlot = current->localCount - 1;
            } else {
                Token hiddenStop = {.start = "", .length = 0, .line = varName.line, .column = varName.column};
                addLocal(hiddenStop);
                markInitialized();
                stopSlot = current->localCount - 1;
            }
        } else {
            // 1 argument: range(stop)
            Token hiddenStop = {.start = "", .length = 0, .line = varName.line, .column = varName.column};
            addLocal(hiddenStop);
            markInitialized();
            stopSlot = current->localCount - 1;
        }

        consume(TOKEN_RPAREN, "Expected ')' after range arguments.");
        consume(TOKEN_COLON, "Expected ':' after for clause.");

        // Initialize user loop variable
        if (argCount == 1) {
            emitConstant(INT_VAL(0));
        } else {
            emitBytes(OP_GET_LOCAL, (uint8_t)startSlot);
        }
        addLocal(varName);
        markInitialized();
        int varSlot = current->localCount - 1;

        // Loop Start
        Loop loop;
        loop.start = currentChunk()->count;
        loop.scopeDepth = current->scopeDepth;
        loop.breakCount = 0;
        loop.continueCount = 0;
        loop.enclosing = current->currentLoop;
        current->currentLoop = &loop;

        int exitJump = -1;
        if (argCount <= 2) {
            emitBytes(OP_FOR_RANGE_NEXT, (uint8_t)varSlot);
            emitByte((uint8_t)stopSlot);
            emitByte(0xff);
            emitByte(0xff);
            exitJump = currentChunk()->count - 2;
        } else {
            // Condition: var < stop
            emitBytes(OP_GET_LOCAL, (uint8_t)varSlot);
            emitBytes(OP_GET_LOCAL, (uint8_t)stopSlot);
            emitByte(OP_LESS);
            exitJump = emitJump(OP_JUMP_IF_FALSE);
            emitByte(OP_POP);
        }

        // Body
        block();

        // Patch continues
        for (int i = 0; i < loop.continueCount; i++) {
            patchJump(loop.continueJumps[i]);
        }

        if (argCount <= 2) {
            emitBytes(OP_INCR_LOOP, (uint8_t)varSlot);
            int offset = currentChunk()->count - loop.start + 2;
            if (offset > UINT16_MAX) error("Loop body too large.");
            emitByte((offset >> 8) & 0xff);
            emitByte(offset & 0xff);
            patchJump(exitJump);
        } else {
            // Increment: var += step
            emitBytes(OP_GET_LOCAL, (uint8_t)varSlot);
            emitBytes(OP_GET_LOCAL, (uint8_t)stepSlot);
            emitByte(OP_ADD);
            emitBytes(OP_SET_LOCAL, (uint8_t)varSlot);
            emitByte(OP_POP);
            emitLoop(loop.start);
            patchJump(exitJump);
            emitByte(OP_POP);
        }

        for (int i = 0; i < loop.breakCount; i++) {
            patchJump(loop.breakJumps[i]);
        }

        current->currentLoop = loop.enclosing;
        endScope();
        return;
    }

    beginScope();

    // 1. Evaluate sequence -> stored in hidden slot (seq)
    expression();
    Token hiddenSeq = {.start = "", .length = 0, .line = varName.line, .column = varName.column};
    addLocal(hiddenSeq);
    markInitialized();
    int seqSlot = current->localCount - 1;

    // 2. Initialize hidden index = 0 -> stored in hidden slot (idx)
    emitConstant(INT_VAL(0));
    Token hiddenIdx = {.start = "", .length = 0, .line = varName.line, .column = varName.column};
    addLocal(hiddenIdx);
    markInitialized();
    int idxSlot = current->localCount - 1;

    // 3. User loop variable = None
    emitByte(OP_NONE);
    addLocal(varName);
    markInitialized();
    int varSlot = current->localCount - 1;

    // M2/P1 fix: cache len(seq) ONCE before the loop starts, not on every iteration.
    // Emit: hidden_len = len(seq)
    emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
    Token lenTokPre = {.start = "len", .length = 3, .line = varName.line, .column = varName.column};
    uint8_t lenMethodPre = identifierConstant(&lenTokPre);
    emitBytes(OP_CALL_METHOD, lenMethodPre);
    emitByte(0);
    Token hiddenLen = {.start = "", .length = 0, .line = varName.line, .column = varName.column};
    addLocal(hiddenLen);
    markInitialized();
    int lenSlot = current->localCount - 1;

    consume(TOKEN_COLON, "Expected ':' after for clause.");

    // Loop Start
    Loop loop;
    loop.start = currentChunk()->count;
    loop.scopeDepth = current->scopeDepth;
    loop.breakCount = 0;
    loop.continueCount = 0;
    loop.enclosing = current->currentLoop;
    current->currentLoop = &loop;

    // Check condition: idx < cached_len  (no method call here)
    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitBytes(OP_GET_LOCAL, (uint8_t)lenSlot);
    emitByte(OP_LESS);

    int exitJump = emitJump(OP_JUMP_IF_FALSE);
    emitByte(OP_POP);

    // Get seq[idx] and assign to var
    emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitByte(OP_GET_INDEX);
    emitBytes(OP_SET_LOCAL, (uint8_t)varSlot);
    emitByte(OP_POP);

    // Execute body
    block();

    // Patch continue statements
    for (int i = 0; i < loop.continueCount; i++) {
        patchJump(loop.continueJumps[i]);
    }

    // Increment index: idx += 1 (fast in-place local increment)
    emitBytes(OP_INCR_LOCAL, (uint8_t)idxSlot);

    emitLoop(loop.start);

    patchJump(exitJump);
    emitByte(OP_POP);

    // Patch breaks
    for (int i = 0; i < loop.breakCount; i++) {
        patchJump(loop.breakJumps[i]);
    }

    current->currentLoop = loop.enclosing;
    endScope();
}

static void ifStatement(void) {
    expression();
    consume(TOKEN_COLON, "Expected ':' after if condition.");

    int thenJump = emitJump(OP_JUMP_IF_FALSE);
    emitByte(OP_POP);

    block();

    int elseJumps[64];
    int elseCount = 0;
    elseJumps[elseCount++] = emitJump(OP_JUMP);

    patchJump(thenJump);
    emitByte(OP_POP);

    while (match(TOKEN_ELIF)) {
        expression();
        consume(TOKEN_COLON, "Expected ':' after elif condition.");

        int elifJump = emitJump(OP_JUMP_IF_FALSE);
        emitByte(OP_POP);

        block();

        elseJumps[elseCount++] = emitJump(OP_JUMP);

        patchJump(elifJump);
        emitByte(OP_POP);
    }

    if (match(TOKEN_ELSE)) {
        consume(TOKEN_COLON, "Expected ':' after else.");
        block();
    }

    for (int i = 0; i < elseCount; i++) {
        patchJump(elseJumps[i]);
    }
}

static void whileStatement(void) {
    Loop loop;
    loop.start = currentChunk()->count;
    loop.scopeDepth = current->scopeDepth;
    loop.breakCount = 0;
    loop.continueCount = 0;
    loop.enclosing = current->currentLoop;
    current->currentLoop = &loop;

    expression();
    consume(TOKEN_COLON, "Expected ':' after while condition.");

    int exitJump = emitJump(OP_JUMP_IF_FALSE);
    emitByte(OP_POP);

    block();

    for (int i = 0; i < loop.continueCount; i++) {
        patchJump(loop.continueJumps[i]);
    }

    emitLoop(loop.start);

    patchJump(exitJump);
    emitByte(OP_POP);

    for (int i = 0; i < loop.breakCount; i++) {
        patchJump(loop.breakJumps[i]);
    }

    current->currentLoop = loop.enclosing;
}

static void tryStatement(void) {
    consume(TOKEN_COLON, "Expected ':' after 'try'.");

    // M5: Pre-scan ahead for `except TypeName` to encode type in OP_TRY.
    // We need to know the type name before emitting OP_TRY because OP_TRY
    // runs before the try block executes.
    // Encode: [OP_TRY][offset_hi][offset_lo][type_const_idx]
    // type_const_idx = 0xFF means catch-all (no type filter).

    // Emit OP_TRY with jump offset placeholder + type placeholder byte
    emitByte(OP_TRY);
    emitByte(0xff); // offset hi (patched later)
    emitByte(0xff); // offset lo (patched later)
    emitByte(0xff); // type_const_idx placeholder (0xFF = catch-all)
    int tryJump = currentChunk()->count - 3; // points to offset hi byte

    beginScope();
    block();
    endScope();

    // Normal path pops the try handler
    emitByte(OP_POP_TRY);
    int successJump = emitJump(OP_JUMP);

    // Patch the catch target offset (-3 because frame->ip advanced past offset_hi, offset_lo, type_idx)
    int jump = currentChunk()->count - tryJump - 3;
    if (jump > UINT16_MAX) error("Too much code to jump over.");
    currentChunk()->code[tryJump] = (jump >> 8) & 0xff;
    currentChunk()->code[tryJump + 1] = jump & 0xff;
    // Note: type_const_idx is at tryJump + 2 (the 4th byte of OP_TRY)

    // Except block
    if (match(TOKEN_EXCEPT)) {
        beginScope();

        // M5: Parse optional exception type name, then optional 'as var'
        bool hasType = false;
        bool hasVar = false;
        Token exType = {0};
        Token exVar = {0};

        if (match(TOKEN_AS)) {
            // `except as e:`
            consume(TOKEN_IDENTIFIER, "Expected variable name after 'as'.");
            exVar = parser.previous;
            hasVar = true;
        } else if (match(TOKEN_IDENTIFIER)) {
            // `except TypeName:` or `except TypeName as e:`
            hasType = true;
            exType = parser.previous;
            if (match(TOKEN_AS)) {
                consume(TOKEN_IDENTIFIER, "Expected variable name after 'as'.");
                exVar = parser.previous;
                hasVar = true;
            }
        }

        // Patch the type_const_idx byte in OP_TRY (at tryJump + 2)
        if (hasType) {
            ObjString* typeStr = copyString(exType.start, exType.length);
            uint8_t typeIdx = (uint8_t)addConstant(currentChunk(), OBJ_VAL(typeStr));
            if (typeIdx < 0xFF) {
                currentChunk()->code[tryJump + 2] = typeIdx; // set type byte
            }
        }
        // else leave as 0xFF (catch-all)

        if (hasVar) {
            addLocal(exVar);
            markInitialized();
            emitBytes(OP_SET_LOCAL, (uint8_t)(current->localCount - 1));
            emitByte(OP_POP);
        } else {
            // Pop the exception value from stack
            emitByte(OP_POP);
        }

        consume(TOKEN_COLON, "Expected ':' after 'except'.");
        block();
        endScope();
    }

    patchJump(successJump);

    // Optional finally block
    if (match(TOKEN_FINALLY)) {
        consume(TOKEN_COLON, "Expected ':' after 'finally'.");
        block();
    }
}

static void raiseStatement(void) {
    if (check(TOKEN_NEWLINE) || check(TOKEN_DEDENT) || check(TOKEN_EOF)) {
        emitConstant(OBJ_VAL(copyString("RuntimeError", 12)));
    } else {
        expression();
    }
    emitByte(OP_RAISE);

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        match(TOKEN_NEWLINE);
    }
}

static void breakStatement(void) {
    if (current->currentLoop == NULL) {
        error("Can't use 'break' outside of a loop.");
        return;
    }

    consume(TOKEN_BREAK, "Expected 'break'.");

    for (int i = current->localCount - 1; i >= 0; i--) {
        if (current->locals[i].depth > current->currentLoop->scopeDepth) {
            emitByte(OP_POP);
        }
    }

    if (current->currentLoop->breakCount >= 64) {
        error("Too many break statements in loop.");
        return;
    }

    current->currentLoop->breakJumps[current->currentLoop->breakCount++] = emitJump(OP_JUMP);

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        match(TOKEN_NEWLINE);
    }
}

static void continueStatement(void) {
    if (current->currentLoop == NULL) {
        error("Can't use 'continue' outside of a loop.");
        return;
    }

    consume(TOKEN_CONTINUE, "Expected 'continue'.");

    for (int i = current->localCount - 1; i >= 0; i--) {
        if (current->locals[i].depth > current->currentLoop->scopeDepth) {
            emitByte(OP_POP);
        }
    }

    if (current->currentLoop->continueCount >= 64) {
        error("Too many continue statements in loop.");
        return;
    }

    current->currentLoop->continueJumps[current->currentLoop->continueCount++] = emitJump(OP_JUMP);

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        match(TOKEN_NEWLINE);
    }
}

static void returnStatement(void) {
    if (current->type == TYPE_SCRIPT) {
        error("Can't return from top-level code.");
    }

    consume(TOKEN_RETURN, "Expected 'return'.");

    if (check(TOKEN_NEWLINE) || check(TOKEN_DEDENT) || check(TOKEN_EOF) || check(TOKEN_SEMICOLON)) {
        emitReturn();
    } else {
        if (current->type == TYPE_INITIALIZER) {
            error("Can't return a value from __init__.");
        }
        expression();
        emitByte(OP_RETURN);
    }

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        match(TOKEN_NEWLINE);
    }
}

static void passStatement(void) {
    consume(TOKEN_PASS, "Expected 'pass'.");
    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        match(TOKEN_NEWLINE);
    }
}

static void importStatement(void) {
    consume(TOKEN_IMPORT, "Expected 'import'.");
    consume(TOKEN_IDENTIFIER, "Expected module name after 'import'.");

    Token modName = parser.previous;
    uint8_t nameConst = identifierConstant(&modName);

    emitBytes(OP_IMPORT, nameConst);

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        match(TOKEN_NEWLINE);
    }
}

static void fromStatement(void) {
    consume(TOKEN_FROM, "Expected 'from'.");
    consume(TOKEN_IDENTIFIER, "Expected module name after 'from'.");
    Token modName = parser.previous;
    uint8_t modConst = identifierConstant(&modName);

    consume(TOKEN_IMPORT, "Expected 'import' after module name.");

    do {
        consume(TOKEN_IDENTIFIER, "Expected symbol name to import.");
        Token symName = parser.previous;
        uint8_t symConst = identifierConstant(&symName);

        Token aliasName = symName;
        if (check(TOKEN_IDENTIFIER) && parser.current.length == 2 && memcmp(parser.current.start, "as", 2) == 0) {
            advance(); // 'as'
            consume(TOKEN_IDENTIFIER, "Expected alias identifier after 'as'.");
            aliasName = parser.previous;
        }

        uint8_t aliasConst = identifierConstant(&aliasName);
        emitBytes(OP_IMPORT_FROM, modConst);
        emitBytes(symConst, aliasConst);
    } while (match(TOKEN_COMMA));

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        match(TOKEN_NEWLINE);
    }
}

static void yieldStatement(void) {
    consume(TOKEN_YIELD, "Expected 'yield'.");
    current->function->isGenerator = true;

    if (check(TOKEN_NEWLINE) || check(TOKEN_DEDENT) || check(TOKEN_EOF) || check(TOKEN_SEMICOLON)) {
        emitByte(OP_NONE);
    } else {
        expression();
    }

    emitByte(OP_YIELD);

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        match(TOKEN_NEWLINE);
    }
}

static void matchStatement(void) {
    consume(TOKEN_MATCH, "Expected 'match'.");
    expression(); // Target value on stack
    consume(TOKEN_COLON, "Expected ':' after match expression.");
    if (match(TOKEN_NEWLINE)) {}
    consume(TOKEN_INDENT, "Expected indented block after match statement.");

    int exitJumps[128];
    int exitCount = 0;

    while (match(TOKEN_CASE)) {
        if (check(TOKEN_IDENTIFIER) && parser.current.length == 1 && parser.current.start[0] == '_') {
            advance();
            consume(TOKEN_COLON, "Expected ':' after '_'.");
            beginScope();
            block();
            endScope();
            exitJumps[exitCount++] = emitJump(OP_JUMP);
        } else {
            emitByte(OP_DUP); // Duplicate match target
            expression();     // Pattern
            emitByte(OP_EQUAL);

            int nextCaseJump = emitJump(OP_JUMP_IF_FALSE);
            emitByte(OP_POP); // Pop true condition

            consume(TOKEN_COLON, "Expected ':' after case pattern.");
            beginScope();
            block();
            endScope();

            exitJumps[exitCount++] = emitJump(OP_JUMP);

            patchJump(nextCaseJump);
            emitByte(OP_POP); // Pop false condition
        }

        while (match(TOKEN_NEWLINE));
    }

    consume(TOKEN_DEDENT, "Expected unindent after match block.");

    for (int i = 0; i < exitCount; i++) {
        patchJump(exitJumps[i]);
    }

    emitByte(OP_POP); // Pop target value
}

static void synchronize(void) {
    parser.panicMode = false;

    while (parser.current.type != TOKEN_EOF) {
        if (parser.previous.type == TOKEN_NEWLINE || parser.previous.type == TOKEN_DEDENT) return;

        switch (parser.current.type) {
            case TOKEN_CLASS:
            case TOKEN_DEF:
            case TOKEN_IF:
            case TOKEN_WHILE:
            case TOKEN_FOR:
            case TOKEN_RETURN:
            case TOKEN_IMPORT:
            case TOKEN_TRY:
            case TOKEN_MATCH:
                return;
            default:
                ;
        }

        advance();
    }
}

static void withStatement(void) {
    beginScope();

    // 1. Evaluate context manager expression
    expression();
    Token hiddenCtx = {.start = "", .length = 0};
    addLocal(hiddenCtx);
    markInitialized();
    int ctxSlot = current->localCount - 1;

    // 2. Call ctx.__enter__()
    emitBytes(OP_GET_LOCAL, (uint8_t)ctxSlot);
    Token enterTok = {.start = "__enter__", .length = 9};
    uint8_t enterMethod = identifierConstant(&enterTok);
    emitBytes(OP_INVOKE, enterMethod);
    emitByte(0);

    // 3. Optional 'as var'
    if (match(TOKEN_AS)) {
        consume(TOKEN_IDENTIFIER, "Expected variable name after 'as'.");
        addLocal(parser.previous);
        markInitialized();
    } else {
        emitByte(OP_POP);
    }

    consume(TOKEN_COLON, "Expected ':' after with statement.");

    // 4. Try block — OP_TRY now has 4 bytes: [opcode][offset_hi][offset_lo][type_idx]
    // type_idx = 0xFF means catch-all (no type filter)
    emitByte(OP_TRY);
    emitByte(0xff); // offset hi (patched later)
    emitByte(0xff); // offset lo (patched later)
    emitByte(0xff); // type_const_idx = 0xFF (catch-all for with-statement)
    int tryJump = currentChunk()->count - 3; // points to offset hi byte

    beginScope();
    block();
    endScope();

    // 5. Normal completion
    emitByte(OP_POP_TRY);
    emitBytes(OP_GET_LOCAL, (uint8_t)ctxSlot);
    Token exitTok = {.start = "__exit__", .length = 8};
    uint8_t exitMethod = identifierConstant(&exitTok);
    emitBytes(OP_INVOKE, exitMethod);
    emitByte(0);
    emitByte(OP_POP);

    int normalDoneJump = emitJump(OP_JUMP);

    // 6. Exception catch
    int catchJump = currentChunk()->count - tryJump - 3;
    if (catchJump > UINT16_MAX) error("Too much code to jump over.");
    currentChunk()->code[tryJump] = (catchJump >> 8) & 0xff;
    currentChunk()->code[tryJump + 1] = catchJump & 0xff;
    emitBytes(OP_GET_LOCAL, (uint8_t)ctxSlot);
    emitBytes(OP_INVOKE, exitMethod);
    emitByte(0);
    emitByte(OP_POP);
    emitByte(OP_RAISE);

    patchJump(normalDoneJump);
    endScope();
}

static bool isMultiAssignment(void) {
    if (parser.current.type != TOKEN_IDENTIFIER && parser.current.type != TOKEN_LBRACKET) return false;
    Lexer savedLex = lexer;
    Token savedCurr = parser.current;
    Token savedPrev = parser.previous;

    bool hasComma = false;
    bool hasEqual = false;
    Token tok;
    while ((tok = scanToken()).type != TOKEN_EOF && tok.type != TOKEN_NEWLINE && tok.type != TOKEN_COLON) {
        if (tok.type == TOKEN_COMMA) hasComma = true;
        if (tok.type == TOKEN_EQUAL) {
            hasEqual = true;
            break;
        }
    }

    lexer = savedLex;
    parser.current = savedCurr;
    parser.previous = savedPrev;
    return hasComma && hasEqual;
}

static void multiAssignment(void) {
    Token targets[32];
    int targetCount = 0;

    bool isBracketed = match(TOKEN_LBRACKET);
    do {
        consume(TOKEN_IDENTIFIER, "Expected variable name in assignment target.");
        targets[targetCount++] = parser.previous;
        if (targetCount >= 32) {
            error("Cannot unpack more than 32 variables.");
            break;
        }
    } while (match(TOKEN_COMMA));

    if (isBracketed) {
        consume(TOKEN_RBRACKET, "Expected ']' after targets.");
    }

    consume(TOKEN_EQUAL, "Expected '=' in assignment.");

    // Parse RHS expressions
    int rhsCount = 0;
    do {
        expression();
        rhsCount++;
    } while (match(TOKEN_COMMA));

    if (rhsCount > 1) {
        emitBytes(OP_BUILD_LIST, (uint8_t)rhsCount);
    }

    emitBytes(OP_UNPACK, (uint8_t)targetCount);

    for (int i = 0; i < targetCount; i++) {
        uint8_t varArg = 0;
        bool isLocal = false;
        parseVariable(&targets[i], &varArg, &isLocal);
        if (isLocal) {
            markInitialized();
            emitBytes(OP_SET_LOCAL, varArg);
        } else {
            emitBytes(OP_SET_GLOBAL, varArg);
        }
        emitByte(OP_POP);
    }

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        match(TOKEN_NEWLINE);
    }
}

static void statement(void) {
    if (match(TOKEN_NEWLINE)) {
        return;
    }

    if (match(TOKEN_AT)) {
        // Decorator syntax: @decorator
        expression();
        if (match(TOKEN_NEWLINE)) {}
        consume(TOKEN_DEF, "Expected 'def' after decorator.");
        consume(TOKEN_IDENTIFIER, "Expected function name.");
        Token funcName = parser.previous;

        uint8_t global = 0;
        bool isLocal = false;
        parseVariable(&funcName, &global, &isLocal);

        if (isLocal) {
            markInitialized();
        }

        function(TYPE_FUNCTION);

        emitBytes(OP_CALL, 1);

        if (isLocal) {
            emitBytes(OP_SET_LOCAL, (uint8_t)(current->localCount - 1));
            emitByte(OP_POP);
        } else {
            emitBytes(OP_DEFINE_GLOBAL, global);
        }
    } else if (match(TOKEN_WITH)) {
        withStatement();
    } else if (isMultiAssignment()) {
        multiAssignment();
    } else if (match(TOKEN_CLASS)) {
        classDeclaration();
    } else if (match(TOKEN_RECORD)) {
        recordDeclaration();
    } else if (match(TOKEN_ENUM)) {
        enumDeclaration();
    } else if (match(TOKEN_ASYNC)) {
        consume(TOKEN_DEF, "Expected 'def' after 'async'.");
        defDeclaration();
    } else if (check(TOKEN_DEF)) {
        advance();
        defDeclaration();
    } else if (match(TOKEN_IF)) {
        ifStatement();
    } else if (match(TOKEN_WHILE)) {
        whileStatement();
    } else if (match(TOKEN_FOR)) {
        forStatement();
    } else if (match(TOKEN_TRY)) {
        tryStatement();
    } else if (match(TOKEN_RAISE)) {
        raiseStatement();
    } else if (check(TOKEN_MATCH)) {
        matchStatement();
    } else if (check(TOKEN_YIELD)) {
        yieldStatement();
    } else if (check(TOKEN_BREAK)) {
        breakStatement();
    } else if (check(TOKEN_CONTINUE)) {
        continueStatement();
    } else if (check(TOKEN_RETURN)) {
        returnStatement();
    } else if (check(TOKEN_PASS)) {
        passStatement();
    } else if (check(TOKEN_FROM)) {
        fromStatement();
    } else if (check(TOKEN_IMPORT)) {
        importStatement();
    } else {
        expressionStatement();
    }
}

static void declaration(void) {
    statement();

    if (parser.panicMode) synchronize();
}

ObjFunction* compile(const char* source) {
    initLexer(source);
    Compiler compiler;
    initCompiler(&compiler, TYPE_SCRIPT);

    parser.hadError = false;
    parser.panicMode = false;

    advance();

    while (!match(TOKEN_EOF)) {
        declaration();
    }

    ObjFunction* function = endCompiler();
    return parser.hadError ? NULL : function;
}

void markCompilerRoots(void) {
    Compiler* compiler = current;
    while (compiler != NULL) {
        markObject((Obj*)compiler->function);
        compiler = compiler->enclosing;
    }
}
