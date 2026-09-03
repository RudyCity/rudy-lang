#include "rudy/compiler_internal.h"

static void expressionStatement(void) {
    expression();

    if (current->lastOp >= OP_SET_LOCAL_0 && current->lastOp <= OP_SET_LOCAL_7 && currentChunk()->count > 0) {
        currentChunk()->code[currentChunk()->count - 1] += (OP_SET_LOCAL_POP_0 - OP_SET_LOCAL_0);
    } else if (current->lastOp == OP_SET_LOCAL && currentChunk()->count >= 2) {
        currentChunk()->code[currentChunk()->count - 2] = OP_SET_LOCAL_POP;
    } else if (current->lastOp == OP_SET_INDEX && currentChunk()->count > 0 && currentChunk()->code[currentChunk()->count - 1] == OP_SET_INDEX) {
        currentChunk()->code[currentChunk()->count - 1] = OP_SET_INDEX_POP;
    } else if (current->lastOp == OP_INCR_LOCAL || current->lastOp == OP_DECR_LOCAL) {
        // In-place local operation: no value on stack
    } else {
        emitByte(OP_POP);
    }
    current->lastOp = 0;
    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
    }
}

static void forStatement(void) {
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
    consume(TOKEN_IN, "Expected 'in' after for loop variable.");

    // Fast-path: optimize `for var in range(...)` when single variable
    if (targetCount == 1 && check(TOKEN_IDENTIFIER) && parser.current.length == 5 &&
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
        beginScope();
        block();
        endScope();

        // Patch continues
        for (int i = 0; i < loop.continueCount; i++) {
            patchJump(loop.continueJumps[i]);
        }

        if (argCount <= 2) {
            emitBytes(OP_INCR_LOOP, (uint8_t)varSlot);
            emitByte((uint8_t)stopSlot);
            int offset = currentChunk()->count - (loop.start + 5) + 2;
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

    // 3. User loop variables = None
    int varSlots[16];
    for (int i = 0; i < targetCount; i++) {
        emitByte(OP_NONE);
        addLocal(targets[i]);
        markInitialized();
        varSlots[i] = current->localCount - 1;
    }

    // Cache len(seq) ONCE before the loop starts
    emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
    Token lenTokPre = {.start = "len", .length = 3, .line = varName.line, .column = varName.column};
    int lenMethodPre = identifierConstant(&lenTokPre);
    emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, lenMethodPre);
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

    // Check condition: idx < cached_len
    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitBytes(OP_GET_LOCAL, (uint8_t)lenSlot);
    emitByte(OP_LESS);

    int exitJump = emitJump(OP_JUMP_IF_FALSE);
    emitByte(OP_POP);

    // Get seq[idx] and assign to loop variables
    emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitByte(OP_GET_INDEX);
    if (targetCount > 1) {
        emitBytes(OP_UNPACK, (uint8_t)targetCount);
        for (int i = 0; i < targetCount; i++) {
            emitBytes(OP_SET_LOCAL, (uint8_t)varSlots[i]);
            emitByte(OP_POP);
        }
    } else {
        emitBytes(OP_SET_LOCAL, (uint8_t)varSlots[0]);
        emitByte(OP_POP);
    }

    // Execute body
    beginScope();
    block();
    endScope();

    // Patch continue statements
    for (int i = 0; i < loop.continueCount; i++) {
        patchJump(loop.continueJumps[i]);
    }

    // Increment index: idx += 1
    emitBytes(OP_INCR_LOCAL, (uint8_t)idxSlot);

    emitLoop(loop.start);

    patchJump(exitJump);
    emitByte(OP_POP);

    // Check for optional 'else:' block
    if (match(TOKEN_ELSE)) {
        consume(TOKEN_COLON, "Expected ':' after 'else'.");
        beginScope();
        block();
        endScope();
    }

    // Patch breaks (break skips else)
    for (int i = 0; i < loop.breakCount; i++) {
        patchJump(loop.breakJumps[i]);
    }

    current->currentLoop = loop.enclosing;
    endScope();
}

static int emitConditionJump(void) {
    if (!current->hasLogicalOp && currentChunk()->count > 0) {
        uint8_t lastByte = currentChunk()->code[currentChunk()->count - 1];
        if (lastByte == OP_GREATER) {
            currentChunk()->code[currentChunk()->count - 1] = OP_JUMP_IF_NOT_GREATER;
            emitByte(0xff);
            emitByte(0xff);
            return currentChunk()->count - 2;
        } else if (lastByte == OP_LESS) {
            currentChunk()->code[currentChunk()->count - 1] = OP_JUMP_IF_NOT_LESS;
            emitByte(0xff);
            emitByte(0xff);
            return currentChunk()->count - 2;
        } else if (lastByte == OP_EQUAL) {
            currentChunk()->code[currentChunk()->count - 1] = OP_JUMP_IF_NOT_EQUAL;
            emitByte(0xff);
            emitByte(0xff);
            return currentChunk()->count - 2;
        } else if (lastByte == OP_GREATER_EQUAL) {
            currentChunk()->code[currentChunk()->count - 1] = OP_JUMP_IF_NOT_GREATER_EQUAL;
            emitByte(0xff);
            emitByte(0xff);
            return currentChunk()->count - 2;
        } else if (lastByte == OP_LESS_EQUAL) {
            currentChunk()->code[currentChunk()->count - 1] = OP_JUMP_IF_NOT_LESS_EQUAL;
            emitByte(0xff);
            emitByte(0xff);
            return currentChunk()->count - 2;
        }
    }
    return emitJump(OP_POP_JUMP_IF_FALSE);
}

static void ifStatement(void) {
    bool prevLogical = current->hasLogicalOp;
    current->hasLogicalOp = false;
    expression();
    consume(TOKEN_COLON, "Expected ':' after if condition.");

    int thenJump = emitConditionJump();
    current->hasLogicalOp = prevLogical;

    block();

    int elseJumps[64];
    int elseCount = 0;
    elseJumps[elseCount++] = emitJump(OP_JUMP);

    patchJump(thenJump);

    while (match(TOKEN_ELIF)) {
        prevLogical = current->hasLogicalOp;
        current->hasLogicalOp = false;
        expression();
        consume(TOKEN_COLON, "Expected ':' after elif condition.");

        int elifJump = emitConditionJump();
        current->hasLogicalOp = prevLogical;

        block();

        elseJumps[elseCount++] = emitJump(OP_JUMP);

        patchJump(elifJump);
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

    beginScope();
    block();
    endScope();

    for (int i = 0; i < loop.continueCount; i++) {
        patchJump(loop.continueJumps[i]);
    }

    emitLoop(loop.start);

    patchJump(exitJump);
    emitByte(OP_POP);

    // Check for optional 'else:' block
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
    bool hasExcept = false;
    if (match(TOKEN_EXCEPT)) {
        hasExcept = true;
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

    if (match(TOKEN_ELSE)) {
        int exceptSkipElse = -1;
        if (hasExcept) {
            exceptSkipElse = emitJump(OP_JUMP);
        }
        patchJump(successJump);

        consume(TOKEN_COLON, "Expected ':' after 'else'.");
        beginScope();
        block();
        endScope();

        if (exceptSkipElse != -1) {
            patchJump(exceptSkipElse);
        }
    } else {
        patchJump(successJump);
    }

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
    if (current->type == TYPE_SCRIPT) error("Can't return from top-level code.");
    consume(TOKEN_RETURN, "Expected 'return'.");
    if (check(TOKEN_NEWLINE) || check(TOKEN_DEDENT) || check(TOKEN_EOF) || check(TOKEN_SEMICOLON)) {
        emitReturn();
    } else {
        if (current->type == TYPE_INITIALIZER) error("Can't return a value from __init__.");
        expression();
        if (match(TOKEN_COMMA)) {
            int count = 1;
            while (!check(TOKEN_NEWLINE) && !check(TOKEN_DEDENT) && !check(TOKEN_EOF) && !check(TOKEN_SEMICOLON)) {
                expression();
                count++;
                if (!match(TOKEN_COMMA)) break;
            }
            emitBytes(OP_BUILD_LIST, (uint8_t)count);
        }
        emitByte(OP_RETURN);
    }
    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) match(TOKEN_NEWLINE);
}

static void passStatement(void) {
    consume(TOKEN_PASS, "Expected 'pass'.");
    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) match(TOKEN_NEWLINE);
}

static int parseDottedModuleName(void) {
    char buf[256];
    int len = 0;
    while (match(TOKEN_DOT)) {
        if (len < (int)sizeof(buf) - 1) buf[len++] = '.';
    }
    consume(TOKEN_IDENTIFIER, "Expected module name.");
    int n = parser.previous.length;
    if (len + n < (int)sizeof(buf)) {
        memcpy(buf + len, parser.previous.start, n);
        len += n;
    }
    while (match(TOKEN_DOT)) {
        if (len < (int)sizeof(buf) - 1) buf[len++] = '.';
        consume(TOKEN_IDENTIFIER, "Expected identifier after '.' in module name.");
        n = parser.previous.length;
        if (len + n < (int)sizeof(buf)) {
            memcpy(buf + len, parser.previous.start, n);
            len += n;
        }
    }
    buf[len] = '\0';
    ObjString* str = copyString(buf, len);
    return makeConstant(OBJ_VAL(str));
}

static void importStatement(void) {
    consume(TOKEN_IMPORT, "Expected 'import'.");
    do {
        int nameConst = parseDottedModuleName();
        int aliasConst = nameConst;
        if (match(TOKEN_AS)) {
            consume(TOKEN_IDENTIFIER, "Expected alias identifier after 'as'.");
            Token aliasName = parser.previous;
            aliasConst = identifierConstant(&aliasName);
        }
        if (nameConst <= UINT8_MAX && aliasConst <= UINT8_MAX) {
            emitBytes(OP_IMPORT, (uint8_t)nameConst);
            emitByte((uint8_t)aliasConst);
        } else {
            emitByte(OP_IMPORT_16);
            emitByte((uint8_t)((nameConst >> 8) & 0xff));
            emitByte((uint8_t)(nameConst & 0xff));
            emitByte((uint8_t)((aliasConst >> 8) & 0xff));
            emitByte((uint8_t)(aliasConst & 0xff));
        }
    } while (match(TOKEN_COMMA));

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
    }
}

static void fromStatement(void) {
    consume(TOKEN_FROM, "Expected 'from'.");
    int modConst = parseDottedModuleName();

    consume(TOKEN_IMPORT, "Expected 'import' after module name.");

    if (match(TOKEN_STAR)) {
        ObjString* starStr = copyString("*", 1);
        uint8_t starConst = (uint8_t)makeConstant(OBJ_VAL(starStr));
        emitBytes(OP_IMPORT_FROM, (uint8_t)modConst);
        emitBytes(starConst, starConst);
    } else {
        do {
            consume(TOKEN_IDENTIFIER, "Expected symbol name to import.");
            Token symName = parser.previous;
            uint8_t symConst = (uint8_t)identifierConstant(&symName);

            Token aliasName = symName;
            if (match(TOKEN_AS)) {
                consume(TOKEN_IDENTIFIER, "Expected alias identifier after 'as'.");
                aliasName = parser.previous;
            }

            uint8_t aliasConst = (uint8_t)identifierConstant(&aliasName);
            emitBytes(OP_IMPORT_FROM, (uint8_t)modConst);
            emitBytes(symConst, aliasConst);
        } while (match(TOKEN_COMMA));
    }

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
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

void synchronize(void) {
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

static bool isMultiAssignment(void) {
    if (parser.current.type != TOKEN_IDENTIFIER && parser.current.type != TOKEN_LBRACKET) return false;
    Lexer savedLex = lexer;
    Token savedCurr = parser.current;
    Token savedPrev = parser.previous;

    bool hasComma = false;
    bool hasEqual = false;
    int depth = 0;
    Token tok;
    while ((tok = scanToken()).type != TOKEN_EOF && tok.type != TOKEN_NEWLINE && tok.type != TOKEN_COLON) {
        if (tok.type == TOKEN_LPAREN || tok.type == TOKEN_LBRACKET || tok.type == TOKEN_LBRACE) {
            depth++;
        } else if (tok.type == TOKEN_RPAREN || tok.type == TOKEN_RBRACKET || tok.type == TOKEN_RBRACE) {
            depth--;
        } else if (depth == 0) {
            if (tok.type == TOKEN_COMMA) hasComma = true;
            if (tok.type == TOKEN_EQUAL) {
                hasEqual = true;
                break;
            }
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
        int varArg = 0;
        bool isLocal = false;
        parseVariable(&targets[i], &varArg, &isLocal);
        if (isLocal) {
            markInitialized();
            emitBytes(OP_SET_LOCAL, (uint8_t)varArg);
        } else {
            emitConstOp(OP_SET_GLOBAL, OP_SET_GLOBAL_16, varArg);
        }
        emitByte(OP_POP);
    }

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        match(TOKEN_NEWLINE);
    }
}

static void assertStatement(void) {
    expression();
    int passJump = emitJump(OP_JUMP_IF_TRUE);
    emitByte(OP_POP);

    emitConstant(OBJ_VAL(copyString("AssertionError: ", 16)));
    if (match(TOKEN_COMMA)) {
        Token strTok = {.start = "str", .length = 3};
        int strConst = identifierConstant(&strTok);
        emitConstOp(OP_GET_GLOBAL, OP_GET_GLOBAL_16, strConst);
        expression();
        emitBytes(OP_CALL, 1);
        emitByte(OP_ADD);
    } else {
        emitConstant(OBJ_VAL(copyString("Assertion failed", 16)));
        emitByte(OP_ADD);
    }
    emitByte(OP_RAISE);

    patchJump(passJump);
    emitByte(OP_POP);

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) match(TOKEN_NEWLINE);
}

static void delStatement(void) {
    consume(TOKEN_IDENTIFIER, "Expected target after 'del'.");
    Token varName = parser.previous;

    if (match(TOKEN_LBRACKET)) {
        namedVariable(varName, false);
        expression();
        consume(TOKEN_RBRACKET, "Expected ']' after index in del.");
        emitByte(OP_DELETE_INDEX);
    } else if (match(TOKEN_DOT)) {
        namedVariable(varName, false);
        consume(TOKEN_IDENTIFIER, "Expected property name after '.'.");
        int prop = identifierConstant(&parser.previous);
        emitBytes(OP_DELETE_PROPERTY, (uint8_t)prop);
    } else {
        emitByte(OP_NONE);
        int varArg = 0;
        bool isLocal = false;
        parseVariable(&varName, &varArg, &isLocal);
        if (isLocal) {
            emitBytes(OP_SET_LOCAL, (uint8_t)varArg);
        } else {
            emitConstOp(OP_SET_GLOBAL, OP_SET_GLOBAL_16, varArg);
        }
        emitByte(OP_POP);
    }

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) match(TOKEN_NEWLINE);
}

static void globalStatement(void) {
    do {
        consume(TOKEN_IDENTIFIER, "Expected variable name after 'global'.");
        Token varName = parser.previous;
        if (current->explicitGlobalCount < 64) {
            current->explicitGlobals[current->explicitGlobalCount++] = varName;
        }
    } while (match(TOKEN_COMMA));

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        match(TOKEN_NEWLINE);
    }
}

void nonlocalStatement(void) {
    if (current->enclosing == NULL) {
        error("nonlocal cannot be used at module level.");
        return;
    }
    do {
        consume(TOKEN_IDENTIFIER, "Expected variable name after 'nonlocal'.");
        Token varName = parser.previous;
        int upvalue = resolveUpvalue(current, &varName);
        if (upvalue == -1) {
            error("no binding for nonlocal variable found.");
            return;
        }
        if (current->explicitNonlocalCount < 64) {
            current->explicitNonlocals[current->explicitNonlocalCount++] = varName;
        }
    } while (match(TOKEN_COMMA));

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        match(TOKEN_NEWLINE);
    }
}

void statement(void) {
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
        int global = 0;
        bool isLocal = false;
        parseVariable(&funcName, &global, &isLocal);
        if (isLocal) markInitialized();

        function(TYPE_FUNCTION);
        emitBytes(OP_CALL, 1);

        if (isLocal) {
            emitBytes(OP_SET_LOCAL, (uint8_t)(current->localCount - 1));
            emitByte(OP_POP);
        } else {
            emitConstOp(OP_DEFINE_GLOBAL, OP_DEFINE_GLOBAL_16, global);
        }
    } else if (match(TOKEN_ASSERT)) {
        assertStatement();
    } else if (match(TOKEN_DEL)) {
        delStatement();
    } else if (match(TOKEN_GLOBAL)) {
        globalStatement();
    } else if (match(TOKEN_NONLOCAL)) {
        nonlocalStatement();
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
        if (match(TOKEN_DEF)) {
            defDeclaration();
        } else if (match(TOKEN_WITH)) {
            asyncWithStatement();
        } else if (match(TOKEN_FOR)) {
            asyncForStatement();
        } else {
            errorAtCurrent("Expected 'def', 'with', or 'for' after 'async'.");
        }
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

void declaration(void) {
    statement();

    if (parser.panicMode) synchronize();
}
