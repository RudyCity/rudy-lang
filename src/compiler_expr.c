#include "rudy/compiler_internal.h"

void binary(bool canAssign) {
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
        case TOKEN_IS_NOT:        emitByte(OP_NOT_EQUAL); break;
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
        case TOKEN_SLASH_SLASH:   emitByte(OP_FLOOR_DIVIDE); break;
        case TOKEN_PERCENT:       emitByte(OP_MODULO); break;
        case TOKEN_STAR_STAR:     emitByte(OP_POWER); break;
        case TOKEN_AT:            emitByte(OP_MATMUL); break;
        case TOKEN_AMP:           emitByte(OP_BIT_AND); break;
        case TOKEN_PIPE:          emitByte(OP_BIT_OR); break;
        case TOKEN_CARET:         emitByte(OP_BIT_XOR); break;
        case TOKEN_LEFT_SHIFT:    emitByte(OP_SHIFT_LEFT); break;
        case TOKEN_RIGHT_SHIFT:   emitByte(OP_SHIFT_RIGHT); break;
        case TOKEN_IN:            emitByte(OP_IN); break;
        case TOKEN_NOT_IN:        emitBytes(OP_IN, OP_NOT); break;
        default: return;
    }
}

void call(bool canAssign) {
    (void)canAssign;
    bool hasVarargs = false;
    bool hasKwargs = false;
    uint8_t argCount = argumentList(&hasVarargs, &hasKwargs);
    if (hasKwargs) {
        emitBytes(OP_CALL_KW, argCount);
    } else if (hasVarargs) {
        emitBytes(OP_CALL_VARARGS, argCount);
    } else if (argCount == 0) {
        emitByte(OP_CALL_0);
    } else if (argCount == 1) {
        emitByte(OP_CALL_1);
    } else if (argCount == 2) {
        emitByte(OP_CALL_2);
    } else if (argCount == 3) {
        emitByte(OP_CALL_3);
    } else {
        emitBytes(OP_CALL, argCount);
    }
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
    } else if (match(TOKEN_LPAREN)) {
        bool hasVarargs = false;
        bool hasKwargs = false;
        uint8_t argCount = argumentList(&hasVarargs, &hasKwargs);
        if (hasKwargs) {
            emitBytes(OP_INVOKE_KW, (uint8_t)name);
            emitByte(argCount);
        } else if (hasVarargs) {
            emitBytes(OP_INVOKE_VARARGS, (uint8_t)name);
            emitByte(argCount);
        } else {
            if (name <= UINT8_MAX) {
                emitBytes(OP_INVOKE, (uint8_t)name);
            } else {
                emitByte(OP_INVOKE_16);
                emitByte((uint8_t)((name >> 8) & 0xff));
                emitByte((uint8_t)(name & 0xff));
            }
            emitByte(argCount);
        }
    } else {
        emitConstOp(OP_GET_PROPERTY, OP_GET_PROPERTY_16, name);
    }
}

void safeDot(bool canAssign) {
    (void)canAssign;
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

void pipeOp(bool canAssign) {
    (void)canAssign;
    consume(TOKEN_IDENTIFIER, "Expected function name after '|>'.");
    Token funcTok = parser.previous;
    namedVariable(funcTok, false);
    emitByte(OP_SWAP);
    emitBytes(OP_CALL, 1);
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
    if (check(TOKEN_RPAREN)) {
        advance();
        emitBytes(OP_BUILD_LIST, 0);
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
        emitBytes(OP_BUILD_LIST, (uint8_t)count);
        return;
    }
    consume(TOKEN_RPAREN, "Expected ')' after expression.");
}

void number(bool canAssign) {
    (void)canAssign;
    if (parser.previous.type == TOKEN_INT) {
        int64_t value = (int64_t)strtoll(parser.previous.start, NULL, 0);
        emitConstant(INT_VAL(value));
    } else {
        double value = strtod(parser.previous.start, NULL);
        emitConstant(FLOAT_VAL(value));
    }
}

void string(bool canAssign) {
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

            char* exprStr = ALLOCATE(char, exprLen + 1);
            memcpy(exprStr, content + exprStart, exprLen);
            exprStr[exprLen] = '\0';

            // Push 'str' function
            Token strTok = {.start = "str", .length = 3};
            int strConst = identifierConstant(&strTok);
            emitConstOp(OP_GET_GLOBAL, OP_GET_GLOBAL_16, strConst);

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

// List & List Comprehension: [1, 2] or [x * 2 for x in nums]
void listLiteral(bool canAssign) {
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
    int depth = (savedCurr.type == TOKEN_LBRACKET || savedCurr.type == TOKEN_LPAREN || savedCurr.type == TOKEN_LBRACE) ? 1 : 0;
    Token tok;
    while ((tok = scanToken()).type != TOKEN_EOF) {
        if (tok.type == TOKEN_LBRACKET || tok.type == TOKEN_LPAREN || tok.type == TOKEN_LBRACE) depth++;
        else if (tok.type == TOKEN_RBRACKET || tok.type == TOKEN_RPAREN || tok.type == TOKEN_RBRACE) {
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
    int exprDepth = 0;
    while (!check(TOKEN_EOF)) {
        if (check(TOKEN_FOR) && exprDepth == 0) break;
        if (check(TOKEN_LBRACKET) || check(TOKEN_LPAREN) || check(TOKEN_LBRACE)) exprDepth++;
        else if (check(TOKEN_RBRACKET) || check(TOKEN_RPAREN) || check(TOKEN_RBRACE)) {
            if (exprDepth > 0) exprDepth--;
        }
        advance();
    }
    const char* exprEnd = parser.previous.start + parser.previous.length;
    int exprLen = (int)(exprEnd - exprStart);

    consume(TOKEN_FOR, "Expected 'for' in list comprehension.");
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

    Compiler comp;
    initCompiler(&comp, TYPE_FUNCTION);
    comp.function->name = copyString("<listcomp>", 10);
    beginScope();

    // 1. Target list on stack: slot [list]
    emitBytes(OP_BUILD_LIST, 0);
    addLocal((Token){.start = "", .length = 0});
    markInitialized();
    int listSlot = current->localCount - 1;

    // 2. Evaluate sequence expression -> stored in hidden slot (seq)
    parsePrecedence(PREC_OR);
    addLocal((Token){.start = "", .length = 0});
    markInitialized();
    int seqSlot = current->localCount - 1;

    // 3. Hidden index counter = 0
    emitConstant(INT_VAL(0));
    addLocal((Token){.start = "", .length = 0});
    markInitialized();
    int idxSlot = current->localCount - 1;

    // 4. User variables = None
    int varSlots[16];
    for (int i = 0; i < targetCount; i++) {
        emitByte(OP_NONE);
        addLocal(loopTargets[i]);
        markInitialized();
        varSlots[i] = current->localCount - 1;
    }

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
    int lenConst = identifierConstant(&lenTok);
    emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, lenConst);
    emitByte(0);
    emitByte(OP_LESS);

    int exitJump = emitJump(OP_JUMP_IF_FALSE);
    emitByte(OP_POP);

    // Assign seq[idx] to vars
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
    int appendConst = identifierConstant(&appendTok);
    emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, appendConst);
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

    // Return the list
    emitBytes(OP_GET_LOCAL, (uint8_t)listSlot);
    emitByte(OP_RETURN);

    ObjFunction* fn = endCompiler();
    emitConstOp(OP_CLOSURE, OP_CLOSURE_16, makeConstant(OBJ_VAL(fn)));

    for (int i = 0; i < fn->upvalueCount; i++) {
        emitByte(comp.upvalues[i].isLocal ? 1 : 0);
        emitByte(comp.upvalues[i].index);
    }
    emitBytes(OP_CALL, 0);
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

    uint8_t augOp = 0;
    if (canAssign) {
        if (match(TOKEN_PLUS_EQUAL)) augOp = OP_ADD;
        else if (match(TOKEN_MINUS_EQUAL)) augOp = OP_SUBTRACT;
        else if (match(TOKEN_STAR_EQUAL)) augOp = OP_MULTIPLY;
        else if (match(TOKEN_SLASH_EQUAL)) augOp = OP_DIVIDE;
        else if (match(TOKEN_SLASH_SLASH_EQUAL)) augOp = OP_FLOOR_DIVIDE;
        else if (match(TOKEN_PERCENT_EQUAL)) augOp = OP_MODULO;
        else if (match(TOKEN_AMP_EQUAL)) augOp = OP_BIT_AND;
        else if (match(TOKEN_PIPE_EQUAL)) augOp = OP_BIT_OR;
        else if (match(TOKEN_CARET_EQUAL)) augOp = OP_BIT_XOR;
        else if (match(TOKEN_LEFT_SHIFT_EQUAL)) augOp = OP_SHIFT_LEFT;
        else if (match(TOKEN_RIGHT_SHIFT_EQUAL)) augOp = OP_SHIFT_RIGHT;
    }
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
        if (getOp16 != 0) {
            emitConstOp(getOp, getOp16, arg);
        } else if (getOp == OP_GET_LOCAL && arg >= 0 && arg <= 7) {
            emitByte((uint8_t)(OP_GET_LOCAL_0 + arg));
        } else {
            emitBytes(getOp, (uint8_t)arg);
        }
        expression();
        emitByte(augOp);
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

void unary(bool canAssign) {
    (void)canAssign;
    TokenType operatorType = parser.previous.type;

    parsePrecedence(operatorType == TOKEN_NOT ? PREC_NOT : PREC_UNARY);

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

void lambdaExpression(bool canAssign) {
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
    emitConstOp(OP_CLOSURE, OP_CLOSURE_16, makeConstant(OBJ_VAL(fn)));

    for (int i = 0; i < fn->upvalueCount; i++) {
        emitByte(compiler.upvalues[i].isLocal ? 1 : 0);
        emitByte(compiler.upvalues[i].index);
    }
}

void awaitExpression(bool canAssign) {
    (void)canAssign;
    parsePrecedence(PREC_UNARY);
    emitByte(OP_AWAIT);
}

