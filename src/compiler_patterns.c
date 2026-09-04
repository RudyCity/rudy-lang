#include "rudy/compiler_internal.h"

void matchStatement(void) {
    consume(TOKEN_MATCH, "Expected 'match'.");
    expression(); // Target value on stack
    consume(TOKEN_COLON, "Expected ':' after match expression.");
    if (match(TOKEN_NEWLINE)) {}
    consume(TOKEN_INDENT, "Expected indented block after match statement.");

    int exitJumps[128];
    int exitCount = 0;

    while (match(TOKEN_CASE)) {
        bool isCapture = false;
        Token captureVar = {0};
        if (check(TOKEN_IDENTIFIER) && !(parser.current.length == 1 && parser.current.start[0] == '_')) {
            const char* p = parser.current.start + parser.current.length;
            while (*p == ' ' || *p == '\t') p++;
            if (*p == ':' || (p[0] == 'i' && p[1] == 'f' && (p[2] == ' ' || p[2] == '\t' || p[2] == '('))) {
                isCapture = true;
                captureVar = parser.current;
                advance();
            }
        }

        if (isCapture) {
            beginScope();
            emitByte(OP_DUP);
            addLocal(captureVar);
            markInitialized();

            if (match(TOKEN_IF)) {
                expression(); // Guard condition using captureVar
                int nextCaseJump = emitJump(OP_JUMP_IF_FALSE);
                emitByte(OP_POP); // Pop true condition
                consume(TOKEN_COLON, "Expected ':' after case guard.");
                block();
                endScope();
                exitJumps[exitCount++] = emitJump(OP_JUMP);
                patchJump(nextCaseJump);
                emitByte(OP_POP); // Pop false condition
                emitByte(OP_POP); // Pop duplicate target value
            } else {
                consume(TOKEN_COLON, "Expected ':' after case variable.");
                block();
                endScope();
                exitJumps[exitCount++] = emitJump(OP_JUMP);
            }
        } else if (check(TOKEN_IDENTIFIER) && parser.current.length == 1 && parser.current.start[0] == '_') {
            advance();
            if (match(TOKEN_IF)) {
                expression(); // Guard condition
                int nextCaseJump = emitJump(OP_JUMP_IF_FALSE);
                emitByte(OP_POP);
                consume(TOKEN_COLON, "Expected ':' after case guard.");
                beginScope(); block(); endScope();
                exitJumps[exitCount++] = emitJump(OP_JUMP);
                patchJump(nextCaseJump);
                emitByte(OP_POP);
            } else {
                consume(TOKEN_COLON, "Expected ':' after '_'.");
                beginScope();
                block();
                endScope();
                exitJumps[exitCount++] = emitJump(OP_JUMP);
            }
        } else {
            emitByte(OP_DUP); // Duplicate match target
            parsePrecedence(PREC_BIT_OR + 1); // First pattern (stops before | and if)
            emitByte(OP_EQUAL);

            while (match(TOKEN_PIPE)) {
                int matchJump = emitJump(OP_JUMP_IF_TRUE);
                emitByte(OP_POP); // Pop false
                emitByte(OP_DUP); // Duplicate match target again
                parsePrecedence(PREC_BIT_OR + 1);
                emitByte(OP_EQUAL);
                patchJump(matchJump);
            }

            if (match(TOKEN_IF)) {
                int falsePatJump = emitJump(OP_JUMP_IF_FALSE);
                emitByte(OP_POP); // Pop true pattern condition
                expression();     // Evaluate guard condition
                patchJump(falsePatJump);
            }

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

static void withStatementHelper(bool isParen) {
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
    uint8_t enterMethod = (uint8_t)identifierConstant(&enterTok);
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

    bool hasNested = false;
    if (match(TOKEN_COMMA)) {
        if (isParen && check(TOKEN_RPAREN)) {
            hasNested = false;
        } else {
            hasNested = true;
        }
    }

    if (!hasNested) {
        if (isParen) {
            consume(TOKEN_RPAREN, "Expected ')' after with items.");
        }
        consume(TOKEN_COLON, "Expected ':' after with statement.");
    }

    // 4. Try block — OP_TRY has 4 bytes: [opcode][offset_hi][offset_lo][type_idx]
    emitByte(OP_TRY);
    emitByte(0xff); // offset hi (patched later)
    emitByte(0xff); // offset lo (patched later)
    emitByte(0xff); // type_const_idx = 0xFF (catch-all for with-statement)
    int tryJump = currentChunk()->count - 3; // points to offset hi byte

    if (hasNested) {
        withStatementHelper(isParen);
    } else {
        beginScope();
        block();
        endScope();
    }

    // 5. Normal completion
    emitByte(OP_POP_TRY);
    emitBytes(OP_GET_LOCAL, (uint8_t)ctxSlot);
    Token exitTok = {.start = "__exit__", .length = 8};
    uint8_t exitMethod = (uint8_t)identifierConstant(&exitTok);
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

void withStatement(void) {
    bool isParen = match(TOKEN_LPAREN);
    withStatementHelper(isParen);
}

static void asyncWithStatementHelper(bool isParen) {
    beginScope();

    // 1. Evaluate context manager expression
    expression();
    Token hiddenCtx = {.start = "", .length = 0};
    addLocal(hiddenCtx);
    markInitialized();
    int ctxSlot = current->localCount - 1;

    // 2. Call await ctx.__aenter__()
    emitBytes(OP_GET_LOCAL, (uint8_t)ctxSlot);
    Token enterTok = {.start = "__aenter__", .length = 10};
    uint8_t enterMethod = (uint8_t)identifierConstant(&enterTok);
    emitBytes(OP_INVOKE, enterMethod);
    emitByte(0);
    emitByte(OP_AWAIT);

    // 3. Optional 'as var'
    if (match(TOKEN_AS)) {
        consume(TOKEN_IDENTIFIER, "Expected variable name after 'as'.");
        addLocal(parser.previous);
        markInitialized();
    } else {
        emitByte(OP_POP);
    }

    bool hasNested = false;
    if (match(TOKEN_COMMA)) {
        if (isParen && check(TOKEN_RPAREN)) {
            hasNested = false;
        } else {
            hasNested = true;
        }
    }

    if (!hasNested) {
        if (isParen) {
            consume(TOKEN_RPAREN, "Expected ')' after async with items.");
        }
        consume(TOKEN_COLON, "Expected ':' after async with statement.");
    }

    // 4. Try block
    emitByte(OP_TRY);
    emitByte(0xff);
    emitByte(0xff);
    emitByte(0xff);
    int tryJump = currentChunk()->count - 3;

    if (hasNested) {
        asyncWithStatementHelper(isParen);
    } else {
        beginScope();
        block();
        endScope();
    }

    // 5. Normal completion: await ctx.__aexit__()
    emitByte(OP_POP_TRY);
    emitBytes(OP_GET_LOCAL, (uint8_t)ctxSlot);
    Token exitTok = {.start = "__aexit__", .length = 9};
    uint8_t exitMethod = (uint8_t)identifierConstant(&exitTok);
    emitBytes(OP_INVOKE, exitMethod);
    emitByte(0);
    emitByte(OP_AWAIT);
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
    emitByte(OP_AWAIT);
    emitByte(OP_POP);
    emitByte(OP_RAISE);

    patchJump(normalDoneJump);
    endScope();
}

void asyncWithStatement(void) {
    bool isParen = match(TOKEN_LPAREN);
    asyncWithStatementHelper(isParen);
}

void asyncForStatement(void) {
    bool isParen = match(TOKEN_LPAREN);
    Token targets[16];
    int targetCount = 0;
    do {
        consume(TOKEN_IDENTIFIER, "Expected loop variable name after 'for'.");
        targets[targetCount++] = parser.previous;
        if (targetCount >= 16) break;
    } while (match(TOKEN_COMMA));
    if (isParen) consume(TOKEN_RPAREN, "Expected ')' after targets.");

    Token varName = targets[0];
    consume(TOKEN_IN, "Expected 'in' after async for loop variable.");

    beginScope();

    // 1. Evaluate async iterable expression
    expression();
    Token hiddenIter = {.start = "", .length = 0, .line = varName.line, .column = varName.column};
    addLocal(hiddenIter);
    markInitialized();
    int iterSlot = current->localCount - 1;

    // 2. Hidden index slot
    emitConstant(INT_VAL(0));
    Token hiddenIdx = {.start = "", .length = 0, .line = varName.line, .column = varName.column};
    addLocal(hiddenIdx);
    markInitialized();
    int idxSlot = current->localCount - 1;

    // 3. User loop variable
    emitByte(OP_NONE);
    addLocal(varName);
    markInitialized();
    int varSlot = current->localCount - 1;

    consume(TOKEN_COLON, "Expected ':' after async for clause.");

    Loop loop;
    loop.start = currentChunk()->count;
    loop.scopeDepth = current->scopeDepth;
    loop.breakCount = 0;
    loop.continueCount = 0;
    loop.enclosing = current->currentLoop;
    current->currentLoop = &loop;

    // Condition: idx < len(seq)
    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    Token lenTok = {.start = "len", .length = 3, .line = varName.line, .column = varName.column};
    emitBytes(OP_GET_GLOBAL, (uint8_t)identifierConstant(&lenTok));
    emitBytes(OP_GET_LOCAL, (uint8_t)iterSlot);
    emitBytes(OP_CALL, 1);
    emitByte(OP_LESS);

    int exitJump = emitJump(OP_JUMP_IF_FALSE);
    emitByte(OP_POP);

    // var = await seq[idx]
    emitBytes(OP_GET_LOCAL, (uint8_t)iterSlot);
    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitByte(OP_GET_INDEX);
    emitByte(OP_AWAIT);
    emitBytes(OP_SET_LOCAL, (uint8_t)varSlot);
    emitByte(OP_POP);

    beginScope();
    block();
    endScope();

    for (int i = 0; i < loop.continueCount; i++) {
        patchJump(loop.continueJumps[i]);
    }
    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitConstant(INT_VAL(1));
    emitByte(OP_ADD);
    emitBytes(OP_SET_LOCAL, (uint8_t)idxSlot);
    emitByte(OP_POP);

    emitLoop(loop.start);
    patchJump(exitJump);
    emitByte(OP_POP);

    if (match(TOKEN_ELSE)) {
        consume(TOKEN_COLON, "Expected ':' after 'else'.");
        beginScope();
        block();
        endScope();
    }

    for (int i = 0; i < loop.breakCount; i++) {
        patchJump(loop.breakJumps[i]);
    }

    current->currentLoop = loop.enclosing;
    endScope();
}

// Dict, Set, Dict Comprehension, and Set Comprehension
void dictOrSetLiteral(bool canAssign) {
    (void)canAssign;
    if (check(TOKEN_RBRACE)) {
        advance();
        emitBytes(OP_BUILD_DICT, 0);
        return;
    }

    Lexer savedLex = lexer;
    Token savedCurr = parser.current;
    Token savedPrev = parser.previous;

    bool isComprehension = false;
    bool hasColon = false;
    int depth = 0;
    Token tok;
    while ((tok = scanToken()).type != TOKEN_EOF) {
        if (tok.type == TOKEN_LBRACE) depth++;
        else if (tok.type == TOKEN_RBRACE) {
            if (depth == 0) break;
            depth--;
        } else if (tok.type == TOKEN_COLON && depth == 0) {
            hasColon = true;
        } else if (tok.type == TOKEN_FOR && depth == 0) {
            isComprehension = true;
            break;
        }
    }

    lexer = savedLex;
    parser.current = savedCurr;
    parser.previous = savedPrev;

    if (!isComprehension) {
        if (hasColon) {
            // Dict literal: {'k': v, ...}
            int count = 0;
            do {
                if (check(TOKEN_RBRACE)) break;
                expression(); // key
                consume(TOKEN_COLON, "Expected ':' after dictionary key.");
                expression(); // value
                count++;
            } while (match(TOKEN_COMMA));
            consume(TOKEN_RBRACE, "Expected '}' after dictionary entries.");
            emitBytes(OP_BUILD_DICT, (uint8_t)count);
            return;
        } else {
            // Set literal: {1, 2, 3}
            int count = 0;
            do {
                if (check(TOKEN_RBRACE)) break;
                expression();
                count++;
            } while (match(TOKEN_COMMA));
            consume(TOKEN_RBRACE, "Expected '}' after set elements.");
            emitBytes(OP_BUILD_SET, (uint8_t)count);
            return;
        }
    }

    // Comprehension: Set comprehension {expr for ...} or Dict comprehension {k: v for ...}
    const char* exprStart = parser.current.start;
    while (!check(TOKEN_FOR) && !check(TOKEN_EOF)) {
        advance();
    }
    const char* exprEnd = parser.previous.start + parser.previous.length;
    int exprLen = (int)(exprEnd - exprStart);

    consume(TOKEN_FOR, "Expected 'for' in comprehension.");

    bool isParen = match(TOKEN_LPAREN);
    bool isBracket = !isParen && match(TOKEN_LBRACKET);
    Token loopTargets[16];
    int starIndex = -1;
    int targetCount = 0;
    do {
        if (isParen && check(TOKEN_RPAREN)) break;
        if (isBracket && check(TOKEN_RBRACKET)) break;
        bool isStar = match(TOKEN_STAR);
        consume(TOKEN_IDENTIFIER, "Expected variable name after 'for'.");
        if (isStar) {
            if (starIndex != -1) error("Multiple starred targets in comprehension.");
            starIndex = targetCount;
        }
        loopTargets[targetCount++] = parser.previous;
        if (targetCount >= 16) break;
    } while (match(TOKEN_COMMA));
    if (isParen) consume(TOKEN_RPAREN, "Expected ')' after targets.");
    if (isBracket) consume(TOKEN_RBRACKET, "Expected ']' after targets.");

    consume(TOKEN_IN, "Expected 'in' after comprehension variable.");

    beginScope();

    if (hasColon) {
        emitBytes(OP_BUILD_DICT, 0);
    } else {
        emitBytes(OP_BUILD_SET, 0);
    }
    addLocal((Token){.start = "", .length = 0});
    markInitialized();
    int collSlot = current->localCount - 1;

    parsePrecedence(PREC_OR); // sequence
    addLocal((Token){.start = "", .length = 0});
    markInitialized();
    int seqSlot = current->localCount - 1;

    emitConstant(INT_VAL(0)); // index = 0
    addLocal((Token){.start = "", .length = 0});
    markInitialized();
    int idxSlot = current->localCount - 1;

    int varSlots[16];
    for (int i = 0; i < targetCount; i++) {
        emitByte(OP_NONE);
        addLocal(loopTargets[i]);
        markInitialized();
        varSlots[i] = current->localCount - 1;
    }

    const char* filterStart = NULL;
    int filterLen = 0;
    bool hasFilter = false;
    if (match(TOKEN_IF)) {
        filterStart = parser.current.start;
        int filterDepth = 0;
        while (!check(TOKEN_EOF)) {
            if (check(TOKEN_LBRACE)) filterDepth++;
            else if (check(TOKEN_RBRACE)) {
                if (filterDepth == 0) break;
                filterDepth--;
            }
            advance();
        }
        filterLen = (int)(parser.previous.start + parser.previous.length - filterStart);
        hasFilter = (filterLen > 0);
    }

    consume(TOKEN_RBRACE, "Expected '}' after comprehension.");

    int loopStart = currentChunk()->count;

    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
    Token lenTok = {.start = "len", .length = 3};
    emitBytes(OP_CALL_METHOD, (uint8_t)identifierConstant(&lenTok));
    emitByte(0);
    emitByte(OP_LESS);

    int exitJump = emitJump(OP_JUMP_IF_FALSE);
    emitByte(OP_POP);

    emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitByte(OP_GET_INDEX);
    if (targetCount > 1 || starIndex != -1) {
        if (starIndex != -1) {
            uint8_t before = (uint8_t)starIndex;
            uint8_t after = (uint8_t)(targetCount - 1 - starIndex);
            emitBytes(OP_UNPACK_EX, before);
            emitByte(after);
        } else {
            emitBytes(OP_UNPACK, (uint8_t)targetCount);
        }
        for (int i = 0; i < targetCount; i++) {
            emitBytes(OP_SET_LOCAL, (uint8_t)varSlots[i]);
            emitByte(OP_POP);
        }
    } else {
        emitBytes(OP_SET_LOCAL, (uint8_t)varSlots[0]);
        emitByte(OP_POP);
    }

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
        emitByte(OP_POP);
    }

    char* exprStr = ALLOCATE(char, exprLen + 1);
    memcpy(exprStr, exprStart, exprLen);
    exprStr[exprLen] = '\0';

    Lexer innerLex = lexer;
    Token innerPrev = parser.previous;
    Token innerCurr = parser.current;

    initLexer(exprStr);
    parser.current = scanToken();

    if (hasColon) {
        emitBytes(OP_GET_LOCAL, (uint8_t)collSlot);
        expression(); // key
        consume(TOKEN_COLON, "Expected ':' in dict comprehension expression.");
        expression(); // value
        emitByte(OP_SET_INDEX);
        emitByte(OP_POP);
    } else {
        emitBytes(OP_GET_LOCAL, (uint8_t)collSlot);
        expression(); // element
        Token addTok = {.start = "add", .length = 3};
        emitBytes(OP_CALL_METHOD, (uint8_t)identifierConstant(&addTok));
        emitByte(1);
        emitByte(OP_POP);
    }

    lexer = innerLex;
    parser.previous = innerPrev;
    parser.current = innerCurr;

    FREE_ARRAY(char, exprStr, exprLen + 1);

    if (filterJump != -1) {
        int skipAppend = emitJump(OP_JUMP);
        patchJump(filterJump);
        emitByte(OP_POP);
        patchJump(skipAppend);
    }

    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitConstant(INT_VAL(1));
    emitByte(OP_ADD);
    emitBytes(OP_SET_LOCAL, (uint8_t)idxSlot);
    emitByte(OP_POP);

    emitLoop(loopStart);

    patchJump(exitJump);
    emitByte(OP_POP);

    emitBytes(OP_GET_LOCAL, (uint8_t)collSlot);
    endScope();
}
