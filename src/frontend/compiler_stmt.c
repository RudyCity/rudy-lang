#include "rudy/frontend/compiler_internal.h"

static void expressionStatement(void) {
    if (check(TOKEN_IDENTIFIER)) {
        Lexer savedLex = lexer;
        Token nextTok = scanToken();
        if (nextTok.type == TOKEN_COLON) {
            lexer = savedLex;
            advance(); // consume identifier
            Token varName = parser.previous;
            advance(); // consume ':'
            parseTypeAnnotation();
            if (match(TOKEN_EQUAL)) {
                expression();
                int arg = resolveLocal(current, &varName);
                if (arg != -1) {
                    if (arg >= 0 && arg <= 7) {
                        emitByte((uint8_t)(OP_SET_LOCAL_POP_0 + arg));
                    } else {
                        emitBytes(OP_SET_LOCAL_POP, (uint8_t)arg);
                    }
                } else if (current->scopeDepth > 0) {
                    declareVariable(&varName);
                    markInitialized();
                    arg = resolveLocal(current, &varName);
                    if (arg >= 0 && arg <= 7) {
                        emitByte((uint8_t)(OP_SET_LOCAL_POP_0 + arg));
                    } else {
                        emitBytes(OP_SET_LOCAL_POP, (uint8_t)arg);
                    }
                } else {
                    int constIdx = identifierConstant(&varName);
                    emitConstOp(OP_SET_GLOBAL, OP_SET_GLOBAL_16, constIdx);
                    emitByte(OP_POP);
                }
            }
            if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
                if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
            }
            return;
        } else if (nextTok.type == TOKEN_DOT) {
            Token propTok = scanToken();
            Token colonTok = scanToken();
            if (propTok.type == TOKEN_IDENTIFIER && colonTok.type == TOKEN_COLON) {
                lexer = savedLex;
                advance(); // consume receiver (e.g. self)
                Token recvName = parser.previous;
                advance(); // consume '.'
                advance(); // consume property name
                Token propName = parser.previous;
                advance(); // consume ':'
                parseTypeAnnotation();
                if (match(TOKEN_EQUAL)) {
                    namedVariable(recvName, false);
                    expression();
                    int propConst = identifierConstant(&propName);
                    emitConstOp(OP_SET_PROPERTY, OP_SET_PROPERTY_16, propConst);
                    emitByte(OP_POP);
                }
                if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
                    if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
                }
                return;
            }
            lexer = savedLex;
        } else {
            lexer = savedLex;
        }
    }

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
    bool isBracket = !isParen && match(TOKEN_LBRACKET);
    Token targets[16];
    int starIndex = -1;
    int targetCount = 0;
    do {
        if (isParen && check(TOKEN_RPAREN)) break;
        if (isBracket && check(TOKEN_RBRACKET)) break;
        bool isStar = match(TOKEN_STAR);
        consume(TOKEN_IDENTIFIER, "Expected loop variable name after 'for'.");
        if (isStar) {
            if (starIndex != -1) error("Multiple starred targets in for loop.");
            starIndex = targetCount;
        }
        targets[targetCount++] = parser.previous;
        if (targetCount >= 16) break;
    } while (match(TOKEN_COMMA));
    if (isParen) consume(TOKEN_RPAREN, "Expected ')' after targets.");
    if (isBracket) consume(TOKEN_RBRACKET, "Expected ']' after targets.");

    Token varName = targets[0];
    consume(TOKEN_IN, "Expected 'in' after for loop variable.");

    // Fast-path: optimize `for var in range(...)` when single variable
    if (targetCount == 1 && starIndex == -1 && check(TOKEN_IDENTIFIER) && parser.current.length == 5 &&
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
        int varSlot = resolveLocal(current, &varName);
        if (varSlot == -1) {
            addLocal(varName);
            markInitialized();
            varSlot = current->localCount - 1;
        } else {
            emitBytes(OP_SET_LOCAL, (uint8_t)varSlot);
            emitByte(OP_POP);
        }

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
            /* KI-14: a negative step must count DOWN, so the loop condition
             * is (step < 0) ? (var > stop) : (var < stop). Previously the
             * condition was hard-coded `var < stop`, making range(5, 0, -1)
             * iterate zero times. Built from existing ops so the JIT sees
             * only opcodes it already knows; stack-balanced. */
            emitBytes(OP_GET_LOCAL, (uint8_t)stepSlot);
            emitConstant(INT_VAL(0));
            emitByte(OP_LESS);
            int gtJump = emitJump(OP_JUMP_IF_FALSE);
            emitByte(OP_POP);                       /* step < 0 is true */
            emitBytes(OP_GET_LOCAL, (uint8_t)varSlot);
            emitBytes(OP_GET_LOCAL, (uint8_t)stopSlot);
            emitByte(OP_GREATER);
            int condEnd = emitJump(OP_JUMP);
            patchJump(gtJump);
            emitByte(OP_POP);                       /* step < 0 is false */
            emitBytes(OP_GET_LOCAL, (uint8_t)varSlot);
            emitBytes(OP_GET_LOCAL, (uint8_t)stopSlot);
            emitByte(OP_LESS);
            patchJump(condEnd);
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

        if (current->scopeDepth == 1) {
            emitBytes(OP_GET_LOCAL, (uint8_t)varSlot);
            emitConstOp(OP_SET_GLOBAL, OP_SET_GLOBAL_16, identifierConstant(&varName));
            emitByte(OP_POP);
        }

        current->currentLoop = loop.enclosing;
        endScope();
        return;
    }

    beginScope();

    // 1. Evaluate sequence -> stored in hidden slot (seq)
    expression();
    emitByte(OP_ITER);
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
        int slot = resolveLocal(current, &targets[i]);
        if (slot == -1) {
            emitByte(OP_NONE);
            addLocal(targets[i]);
            markInitialized();
            varSlots[i] = current->localCount - 1;
        } else {
            varSlots[i] = slot;
        }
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

    if (current->scopeDepth == 1) {
        for (int i = 0; i < targetCount; i++) {
            emitBytes(OP_GET_LOCAL, (uint8_t)varSlots[i]);
            emitConstOp(OP_SET_GLOBAL, OP_SET_GLOBAL_16, identifierConstant(&targets[i]));
            emitByte(OP_POP);
        }
    }

    current->currentLoop = loop.enclosing;
    endScope();
}

static int emitConditionJump(void) {
    /* KI-16: fuse the trailing comparison only while the comparison
     * opcode emitted by THIS condition is still the last byte. A bare
     * last-byte sniff misreads a folded constant's pool index (e.g.
     * False at slot 45 == OP_EQUAL) as an opcode and corrupts the
     * stream: the branch loses its condition, dead code executes, and
     * every later local slot shifts ("no method 'len'", SEGV, hang). */
    if (current->lastCmpOffset != currentChunk()->count - 1) {
        return emitJump(OP_POP_JUMP_IF_FALSE);
    }
    current->lastCmpOffset = -1;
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
        } else if (lastByte == OP_LESS_INT_2) {
            currentChunk()->code[currentChunk()->count - 1] = OP_JUMP_IF_NOT_LESS_INT_2;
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

    // Emit OP_TRY with jump offset placeholder + type placeholder byte
    // 0xFF means catch-all at VM handler level: any exception jumps to except dispatch
    emitByte(OP_TRY);
    emitByte(0xff); // offset hi (patched later)
    emitByte(0xff); // offset lo (patched later)
    emitByte(0xff); // type placeholder (0xFF = catch-all)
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
    currentChunk()->code[tryJump + 2] = 0xff;

    // At catchIp: exceptionVal is on the stack.
    int endJumps[64];
    int endJumpCount = 0;
    bool hasExcept = false;
    bool hasExceptStar = false;
    bool hasOrdinaryExcept = false;

    while (match(TOKEN_EXCEPT)) {
        bool isStar = match(TOKEN_STAR);
        if (isStar && hasOrdinaryExcept) {
            error("Cannot mix 'except' and 'except*' in one try statement.");
        }
        if (!isStar && hasExceptStar) {
            error("Cannot mix 'except' and 'except*' in one try statement.");
        }
        if (isStar) {
            if (!hasExceptStar) emitByte(OP_STAR_INIT);
            hasExceptStar = true;
        } else hasOrdinaryExcept = true;
        hasExcept = true;
        beginScope();

        bool hasType = false;
        bool hasVar = false;
        char typeBuf[256];
        typeBuf[0] = '\0';
        Token exVar = {0};

        if (match(TOKEN_LPAREN)) {
            hasType = true;
            do {
                consume(TOKEN_IDENTIFIER, "Expected exception type name.");
                if (typeBuf[0] != '\0') strncat(typeBuf, "|", sizeof(typeBuf) - strlen(typeBuf) - 1);
                int tlen = parser.previous.length;
                int curlen = (int)strlen(typeBuf);
                if (curlen + tlen < (int)sizeof(typeBuf) - 1) {
                    strncat(typeBuf, parser.previous.start, tlen);
                }
            } while (match(TOKEN_COMMA));
            consume(TOKEN_RPAREN, "Expected ')' after exception types.");
            if (match(TOKEN_AS)) {
                consume(TOKEN_IDENTIFIER, "Expected variable name after 'as'.");
                exVar = parser.previous;
                hasVar = true;
            }
        } else if (match(TOKEN_AS)) {
            // `except as e:`
            consume(TOKEN_IDENTIFIER, "Expected variable name after 'as'.");
            exVar = parser.previous;
            hasVar = true;
        } else if (match(TOKEN_IDENTIFIER)) {
            // `except TypeName:` or `except TypeName as e:`
            hasType = true;
            int tlen = parser.previous.length;
            if (tlen > (int)sizeof(typeBuf) - 1) tlen = (int)sizeof(typeBuf) - 1;
            strncpy(typeBuf, parser.previous.start, tlen);
            typeBuf[tlen] = '\0';
            if (match(TOKEN_AS)) {
                consume(TOKEN_IDENTIFIER, "Expected variable name after 'as'.");
                exVar = parser.previous;
                hasVar = true;
            }
        }

        if (isStar && !hasType) {
            error("except* requires at least one exception type.");
        }
        int nextExceptJump = -1;
        if (hasType && typeBuf[0] != '\0') {
            ObjString* typeStr = copyString(typeBuf, (int)strlen(typeBuf));
            uint8_t typeIdx = (uint8_t)addConstant(currentChunk(), OBJ_VAL(typeStr));
            emitBytes(isStar ? OP_MATCH_EXCEPTION_STAR : OP_MATCH_EXCEPTION, typeIdx);
            nextExceptJump = emitJump(OP_POP_JUMP_IF_FALSE);
        }

        emitByte(isStar ? OP_BEGIN_EXCEPT_STAR : OP_BEGIN_EXCEPT);

        if (hasVar) {
            addLocal(exVar);
            markInitialized();
        } else {
            /* An except-star handler keeps the unmatched remainder on the
               stack. Discard its matched group, not the remainder. */
            if (isStar) emitByte(OP_STAR_DROP_MATCH);
            else emitByte(OP_POP);
        }

        consume(TOKEN_COLON, "Expected ':' after 'except'.");
        int starBodyTryJump = -1;
        if (isStar) {
            /* A failing except-star handler must not skip later clauses.
               Trap each handler error and append it to its per-try stack
               accumulator, then continue processing the remainder. */
            emitByte(OP_TRY);
            emitByte(0xff);
            emitByte(0xff);
            emitByte(0xff);
            starBodyTryJump = currentChunk()->count - 3;
        }
        block();
        if (isStar) {
            emitByte(OP_POP_TRY);
            int starBodyDone = emitJump(OP_JUMP);
            int handlerOffset = currentChunk()->count - starBodyTryJump - 3;
            if (handlerOffset > UINT16_MAX) error("except-star handler too large.");
            currentChunk()->code[starBodyTryJump] = (handlerOffset >> 8) & 0xff;
            currentChunk()->code[starBodyTryJump + 1] = handlerOffset & 0xff;
            currentChunk()->code[starBodyTryJump + 2] = 0xff;
            emitByte(OP_STAR_APPEND_RAISE);
            patchJump(starBodyDone);
        }
        emitByte(OP_END_EXCEPT);
        if (isStar && hasVar) emitByte(OP_STAR_ROTATE_MATCH);
        endScope();

        if (isStar) {
            /* For except*, the remainder stays on the VM stack and must
               pass through every later except* handler. On a false
               match, discard only the matched-None marker. */
            int skipFalseCleanup = emitJump(OP_JUMP);
            if (nextExceptJump != -1) {
                patchJump(nextExceptJump);
                emitByte(OP_STAR_DROP_MATCH);
            }
            patchJump(skipFalseCleanup);
        } else {
            if (endJumpCount < 64) {
                endJumps[endJumpCount++] = emitJump(OP_JUMP);
            }
            if (nextExceptJump != -1) {
                patchJump(nextExceptJump);
            }
        }
    }

    bool hasFinally = check(TOKEN_FINALLY);
    int unhandledJump = -1;

    if (hasExcept) {
        if (hasExceptStar) {
            if (hasFinally) {
                /* Merge handler-raised errors and remaining subgroups first;
                   the existing finally machinery consumes the result. */
                emitByte(OP_STAR_COMBINE);
                emitByte(OP_DUP);
                emitByte(OP_NONE);
                emitByte(OP_IS_NOT);
                unhandledJump = emitJump(OP_JUMP);
            } else {
                emitByte(OP_RAISE_STAR_REMAINDER);
            }
        } else if (hasFinally) {
            emitByte(OP_TRUE);
            unhandledJump = emitJump(OP_JUMP);
        } else {
            emitByte(OP_RAISE);
        }
    } else if (hasFinally) {
        emitByte(OP_TRUE);
        unhandledJump = emitJump(OP_JUMP);
    } else {
        error("Expected 'except' or 'finally' after 'try' block.");
    }

    // Success path (no exception occurred)
    patchJump(successJump);

    if (match(TOKEN_ELSE)) {
        consume(TOKEN_COLON, "Expected ':' after 'else'.");
        beginScope();
        block();
        endScope();
    }

    for (int i = 0; i < endJumpCount; i++) {
        patchJump(endJumps[i]);
    }

    if (match(TOKEN_FINALLY)) {
        emitByte(OP_NONE);
        emitByte(OP_FALSE);
        int normalFinallyJump = emitJump(OP_JUMP);

        if (unhandledJump != -1) {
            patchJump(unhandledJump);
        }
        patchJump(normalFinallyJump);

        consume(TOKEN_COLON, "Expected ':' after 'finally'.");
        beginScope();

        Token hiddenErr = {.start = "", .length = 0, .line = parser.previous.line, .column = 0};
        addLocal(hiddenErr);
        markInitialized();
        int errSlot = current->localCount - 1;

        Token hiddenHasErr = {.start = "", .length = 0, .line = parser.previous.line, .column = 0};
        addLocal(hiddenHasErr);
        markInitialized();
        int hasErrSlot = current->localCount - 1;

        block();

        emitBytes(OP_GET_LOCAL, (uint8_t)hasErrSlot);
        int noRaiseJump = emitJump(OP_POP_JUMP_IF_FALSE);
        emitBytes(OP_GET_LOCAL, (uint8_t)errSlot);
        emitByte(OP_RAISE);
        patchJump(noRaiseJump);

        endScope();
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


/* Python 3.12+ PEP 695 soft keyword: type is only special for
 * a type Identifier = expression declaration. */
static bool lazyImportAhead(void) {
    if (!current->strictPython || !check(TOKEN_IDENTIFIER) ||
        parser.current.length != 4 ||
        memcmp(parser.current.start, "lazy", 4) != 0) return false;
    Lexer saved = lexer;
    Token next = scanToken();
    lexer = saved;
    return next.type == TOKEN_IMPORT;
}

static bool typeAliasAhead(void) {
    if (!current->strictPython || !check(TOKEN_IDENTIFIER) ||
        parser.current.length != 4 ||
        memcmp(parser.current.start, "type", 4) != 0) return false;
    Lexer saved = lexer;
    Token ident = scanToken();
    Token equal = scanToken();
    lexer = saved;
    return ident.type == TOKEN_IDENTIFIER && equal.type == TOKEN_EQUAL;
}

static void typeAliasStatement(void) {
    advance(); /* contextual soft keyword type */
    consume(TOKEN_IDENTIFIER, "Expected alias name after 'type'.");
    Token aliasName = parser.previous;
    int index = 0;
    bool isLocal = false;
    bool predeclared = false;
    /* Strict Python pre-scans function locals, so the alias name may
       already have an OP_UNBOUND slot. Reuse that exact slot instead of
       accidentally keeping the result above it on the VM operand stack. */
    int existing = current->scopeDepth > 0 ? resolveLocal(current, &aliasName) : -1;
    if (existing >= 0) {
        index = existing;
        isLocal = true;
        predeclared = true;
    } else {
        parseVariable(&aliasName, &index, &isLocal);
        if (isLocal) markInitialized();
    }
    consume(TOKEN_EQUAL, "Expected '=' after type alias name.");

    /* Build an unevaluated, zero-parameter function which retains the
     * alias expression in bytecode. TypeAliasType.__value__ invokes and
     * caches it only upon first access (including forward references). */
    Token factory = {.start = "__rudy_make_type_alias__", .length = 24,
                     .line = aliasName.line, .column = aliasName.column};
    namedVariable(factory, false);
    emitConstant(OBJ_VAL(compilerInternIdentifier(&aliasName)));

    Compiler thunk;
    initCompiler(&thunk, TYPE_FUNCTION);
    beginScope();
    expression();
    emitByte(OP_RETURN);
    ObjFunction* fn = endCompiler();
    push(OBJ_VAL(fn));
    int constant = makeConstant(OBJ_VAL(fn));
    emitConstOp(OP_CLOSURE, OP_CLOSURE_16, constant);
    for (int i = 0; i < fn->upvalueCount; ++i) {
        emitByte(thunk.upvalues[i].isLocal ? 1 : 0);
        emitByte(thunk.upvalues[i].index);
    }
    pop();
    emitBytes(OP_CALL, 2);

    if (predeclared) {
        emitBytes(OP_SET_LOCAL, (uint8_t)index);
        emitByte(OP_POP);
    } else if (!isLocal) {
        emitConstOp(OP_DEFINE_GLOBAL, OP_DEFINE_GLOBAL_16, index);
    }
    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        if (!match(TOKEN_SEMICOLON)) match(TOKEN_NEWLINE);
    }
}

void statement(void) {
    while (match(TOKEN_NEWLINE) || match(TOKEN_SEMICOLON));
    if (check(TOKEN_EOF) || check(TOKEN_DEDENT)) {
        return;
    }
    if (check(TOKEN_INDENT)) {
        errorAtCurrent("Unexpected indent.");
        advance();
    }

    if (match(TOKEN_AT)) {
        // Decorator syntax: support stacked multiple decorators @d1 \n @d2
        int decCount = 0;
        do {
            expression();
            decCount++;
            while (match(TOKEN_NEWLINE));
        } while (match(TOKEN_AT));

        consume(TOKEN_DEF, "Expected 'def' after decorator.");
        consume(TOKEN_IDENTIFIER, "Expected function name.");
        Token funcName = parser.previous;
        int global = 0;
        bool isLocal = false;
        parseVariable(&funcName, &global, &isLocal);
        if (isLocal) markInitialized();

        function(TYPE_FUNCTION);
        for (int i = 0; i < decCount; i++) {
            emitBytes(OP_CALL, 1);
        }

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
    } else if (lazyImportAhead()) {
        advance(); /* contextual soft keyword lazy */
        lazyImportStatement();
    } else if (typeAliasAhead()) {
        typeAliasStatement();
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
