#include "rudy/frontend/compiler_internal.h"

void matchStatement(void) {
    consume(TOKEN_MATCH, "Expected 'match'.");
    expression(); // Target value on stack
    consume(TOKEN_COLON, "Expected ':' after match expression.");
    if (match(TOKEN_NEWLINE)) {}
    consume(TOKEN_INDENT, "Expected indented block after match statement.");

    beginScope();
    Token hiddenTarget = {.start = "", .length = 0};
    addLocal(hiddenTarget);
    markInitialized();
    int targetSlot = current->localCount - 1;

    int exitJumps[128];
    int exitCount = 0;

    while (match(TOKEN_CASE)) {
        bool isClassPattern = false;
        Token classTok = {0};
        bool isCapture = false;
        Token captureVar = {0};
        if (check(TOKEN_IDENTIFIER) && !(parser.current.length == 1 && parser.current.start[0] == '_')) {
            const char* p = parser.current.start + parser.current.length;
            while (*p == ' ' || *p == '\t') p++;
            if (*p == '(') {
                isClassPattern = true;
                classTok = parser.current;
                advance();
            } else if (*p == ':' || (p[0] == 'i' && p[1] == 'f' && (p[2] == ' ' || p[2] == '\t'))) {
                isCapture = true;
                captureVar = parser.current;
                advance();
            }
        }

        if (isClassPattern) {
            consume(TOKEN_LPAREN, "Expected '(' after class pattern name.");
            Token isinstTok = {.start = "isinstance", .length = 10};
            namedVariable(isinstTok, false);
            emitBytes(OP_GET_LOCAL, (uint8_t)targetSlot);
            namedVariable(classTok, false);
            emitBytes(OP_CALL, 2);
            int nextCaseJump = emitJump(OP_JUMP_IF_FALSE);
            emitByte(OP_POP); // Pop true condition

            beginScope();
            if (!check(TOKEN_RPAREN)) {
                do {
                    if (check(TOKEN_RPAREN)) break;
                    Token fieldTok;
                    Token varTok;
                    if (check(TOKEN_IDENTIFIER)) {
                        Token id = parser.current;
                        advance();
                        if (match(TOKEN_EQUAL)) {
                            fieldTok = id;
                            consume(TOKEN_IDENTIFIER, "Expected variable name after '=' in keyword pattern.");
                            varTok = parser.previous;
                        } else {
                            fieldTok = id;
                            varTok = id;
                        }
                        emitBytes(OP_GET_LOCAL, (uint8_t)targetSlot);
                        emitConstOp(OP_GET_PROPERTY, OP_GET_PROPERTY_16, identifierConstant(&fieldTok));
                        addLocal(varTok);
                        markInitialized();
                    }
                } while (match(TOKEN_COMMA));
            }
            consume(TOKEN_RPAREN, "Expected ')' after class pattern arguments.");

            if (match(TOKEN_IF)) {
                expression();
                int guardJump = emitJump(OP_JUMP_IF_FALSE);
                emitByte(OP_POP);
                consume(TOKEN_COLON, "Expected ':' after case guard.");
                block();
                endScope();
                exitJumps[exitCount++] = emitJump(OP_JUMP);
                patchJump(guardJump);
                emitByte(OP_POP);
            } else {
                consume(TOKEN_COLON, "Expected ':' after case pattern.");
                block();
                endScope();
                exitJumps[exitCount++] = emitJump(OP_JUMP);
            }

            patchJump(nextCaseJump);
            emitByte(OP_POP); // Pop false condition
        } else if (isCapture) {
            beginScope();
            emitBytes(OP_GET_LOCAL, (uint8_t)targetSlot);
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
            emitBytes(OP_GET_LOCAL, (uint8_t)targetSlot);
            parsePrecedence(PREC_BIT_OR + 1); // First pattern (stops before | and if)
            emitByte(OP_EQUAL);

            while (match(TOKEN_PIPE)) {
                int matchJump = emitJump(OP_JUMP_IF_TRUE);
                emitByte(OP_POP); // Pop false
                emitBytes(OP_GET_LOCAL, (uint8_t)targetSlot);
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

    endScope();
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
