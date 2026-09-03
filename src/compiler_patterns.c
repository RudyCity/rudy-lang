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

void withStatement(void) {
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

    // 4. Try block — OP_TRY has 4 bytes: [opcode][offset_hi][offset_lo][type_idx]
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

void asyncWithStatement(void) {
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
    uint8_t enterMethod = identifierConstant(&enterTok);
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

    consume(TOKEN_COLON, "Expected ':' after async with statement.");

    // 4. Try block
    emitByte(OP_TRY);
    emitByte(0xff);
    emitByte(0xff);
    emitByte(0xff);
    int tryJump = currentChunk()->count - 3;

    beginScope();
    block();
    endScope();

    // 5. Normal completion: await ctx.__aexit__()
    emitByte(OP_POP_TRY);
    emitBytes(OP_GET_LOCAL, (uint8_t)ctxSlot);
    Token exitTok = {.start = "__aexit__", .length = 9};
    uint8_t exitMethod = identifierConstant(&exitTok);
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
    emitBytes(OP_GET_GLOBAL, identifierConstant(&lenTok));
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
