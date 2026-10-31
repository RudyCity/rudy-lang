#include "rudy/frontend/compiler_internal.h"

// -------------------------------------------------------------------------
// List Literals & List Comprehensions
// -------------------------------------------------------------------------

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
    bool hasStar = false;
    int depth = (savedCurr.type == TOKEN_LBRACKET || savedCurr.type == TOKEN_LPAREN || savedCurr.type == TOKEN_LBRACE) ? 1 : 0;
    if (depth == 0) {
        if (savedCurr.type == TOKEN_FOR) isComprehension = true;
        if (savedCurr.type == TOKEN_STAR) hasStar = true;
    }
    Token tok;
    while ((tok = scanToken()).type != TOKEN_EOF) {
        if (tok.type == TOKEN_LBRACKET || tok.type == TOKEN_LPAREN || tok.type == TOKEN_LBRACE) {
            depth++;
        } else if (tok.type == TOKEN_RBRACKET || tok.type == TOKEN_RPAREN || tok.type == TOKEN_RBRACE) {
            if (depth == 0) break;
            depth--;
        } else if (tok.type == TOKEN_FOR && depth == 0) {
            isComprehension = true;
            break;
        } else if (tok.type == TOKEN_STAR && depth == 0) {
            hasStar = true;
        }
    }

    // Restore lexer state
    lexer = savedLex;
    parser.current = savedCurr;
    parser.previous = savedPrev;

    if (!isComprehension) {
        if (!hasStar) {
            // Fast-path standard list literal: [elem1, elem2, ...]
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
        } else {
            // Unpacking list literal: [*a, 1, 2, *b]
            emitBytes(OP_BUILD_LIST, 0);
            if (!check(TOKEN_RBRACKET)) {
                do {
                    if (check(TOKEN_RBRACKET)) break;
                    emitByte(OP_DUP); // duplicate list reference
                    if (match(TOKEN_STAR)) {
                        expression(); // evaluate unpacked sequence
                        Token extTok = {.start = "extend", .length = 6};
                        int extConst = identifierConstant(&extTok);
                        emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, extConst);
                        emitByte(1);
                        emitByte(OP_POP); // pop None returned by extend
                    } else {
                        expression(); // evaluate element
                        Token appTok = {.start = "append", .length = 6};
                        int appConst = identifierConstant(&appTok);
                        emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, appConst);
                        emitByte(1);
                        emitByte(OP_POP); // pop None returned by append
                    }
                } while (match(TOKEN_COMMA));
            }
            consume(TOKEN_RBRACKET, "Expected ']' after list elements.");
            return;
        }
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
    if (exprLen < 0) {
        /* The element scan stopped before it started (e.g. "[  for x in y]"):
         * the element expression is missing entirely, leaving exprEnd before
         * exprStart. Clamp to zero so the sub-lexer below reports a clean
         * syntax error instead of allocating with a wrapped-around size
         * (found by the libFuzzer CI run: allocation-size-too-big). */
        exprLen = 0;
    }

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
    emitByte(OP_ITER);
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

    // Optional 'if' filter expression
    const char* filterStart = NULL;
    int filterLen = 0;
    bool hasFilter = false;
    if (match(TOKEN_IF)) {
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

    // Evaluate filter condition (if present); skip append if false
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
    lexer.parenDepth = 1; /* sub-lexed: suppress NEWLINE inside brackets */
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
    push(OBJ_VAL(fn));
    int constIdx = makeConstant(OBJ_VAL(fn));
    emitConstOp(OP_CLOSURE, OP_CLOSURE_16, constIdx);

    for (int i = 0; i < fn->upvalueCount; i++) {
        emitByte(comp.upvalues[i].isLocal ? 1 : 0);
        emitByte(comp.upvalues[i].index);
    }
    pop();
    emitBytes(OP_CALL, 0);
}

// -------------------------------------------------------------------------
// Dict & Set Literals (with PEP 448 Unpacking) and Comprehensions
// -------------------------------------------------------------------------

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
    bool hasStarStar = false;
    bool hasStar = false;
    int depth = (savedCurr.type == TOKEN_LBRACE || savedCurr.type == TOKEN_LBRACKET || savedCurr.type == TOKEN_LPAREN) ? 1 : 0;
    if (depth == 0) {
        if (savedCurr.type == TOKEN_COLON) hasColon = true;
        if (savedCurr.type == TOKEN_STAR_STAR) hasStarStar = true;
        if (savedCurr.type == TOKEN_STAR) hasStar = true;
        if (savedCurr.type == TOKEN_FOR) isComprehension = true;
    }
    Token tok;
    while ((tok = scanToken()).type != TOKEN_EOF) {
        if (tok.type == TOKEN_LBRACE) {
            depth++;
        } else if (tok.type == TOKEN_RBRACE) {
            if (depth == 0) break;
            depth--;
        } else if (tok.type == TOKEN_COLON && depth == 0) {
            hasColon = true;
        } else if (tok.type == TOKEN_STAR_STAR && depth == 0) {
            hasStarStar = true;
        } else if (tok.type == TOKEN_STAR && depth == 0) {
            hasStar = true;
        } else if (tok.type == TOKEN_FOR && depth == 0) {
            isComprehension = true;
            break;
        }
    }

    lexer = savedLex;
    parser.current = savedCurr;
    parser.previous = savedPrev;

    if (!isComprehension) {
        if (hasColon || hasStarStar) {
            // Dictionary literal: {'k': v, ...} or {**d1, **d2, "k": v}
            if (!hasStarStar) {
                // Fast-path standard dict literal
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
                // Unpacking dictionary literal: {**d1, **d2, "k": v}
                emitBytes(OP_BUILD_DICT, 0); // push [dict]
                do {
                    if (check(TOKEN_RBRACE)) break;
                    emitByte(OP_DUP); // [dict, dict]
                    if (match(TOKEN_STAR_STAR)) {
                        expression(); // [dict, dict, otherDict]
                        Token upTok = {.start = "update", .length = 6};
                        int upConst = identifierConstant(&upTok);
                        emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, upConst);
                        emitByte(1);
                        emitByte(OP_POP); // pops None -> [dict]
                    } else {
                        expression(); // key -> [dict, dict, key]
                        consume(TOKEN_COLON, "Expected ':' after dictionary key.");
                        expression(); // value -> [dict, dict, key, value]
                        emitByte(OP_SET_INDEX_POP); // sets dict[key]=val -> [dict]
                    }
                } while (match(TOKEN_COMMA));
                consume(TOKEN_RBRACE, "Expected '}' after dictionary entries.");
                return;
            }
        } else {
            // Set literal: {1, 2, 3} or {*s1, *s2, 42}
            if (!hasStar) {
                // Fast-path standard set literal
                int count = 0;
                do {
                    if (check(TOKEN_RBRACE)) break;
                    expression();
                    count++;
                } while (match(TOKEN_COMMA));
                consume(TOKEN_RBRACE, "Expected '}' after set elements.");
                emitBytes(OP_BUILD_SET, (uint8_t)count);
                return;
            } else {
                // Unpacking set literal: {*s1, *s2, 42}
                emitBytes(OP_BUILD_SET, 0); // push [set]
                do {
                    if (check(TOKEN_RBRACE)) break;
                    emitByte(OP_DUP); // [set, set]
                    if (match(TOKEN_STAR)) {
                        expression(); // [set, set, other]
                        Token upTok = {.start = "update", .length = 6};
                        int upConst = identifierConstant(&upTok);
                        emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, upConst);
                        emitByte(1);
                        emitByte(OP_POP); // pops None -> [set]
                    } else {
                        expression(); // [set, set, item]
                        Token addTok = {.start = "add", .length = 3};
                        int addConst = identifierConstant(&addTok);
                        emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, addConst);
                        emitByte(1);
                        emitByte(OP_POP); // pops None -> [set]
                    }
                } while (match(TOKEN_COMMA));
                consume(TOKEN_RBRACE, "Expected '}' after set elements.");
                return;
            }
        }
    }

    // Comprehension: Set comprehension {expr for ...} or Dict comprehension {k: v for ...}
    const char* exprStart = parser.current.start;
    while (!check(TOKEN_FOR) && !check(TOKEN_EOF)) {
        advance();
    }
    const char* exprEnd = parser.previous.start + parser.previous.length;
    int exprLen = (int)(exprEnd - exprStart);
    if (exprLen < 0) {
        /* Same missing-element case as the list comprehension (e.g.
         * "{  for x in y}"): clamp so the sub-lexer reports a clean
         * syntax error instead of allocating with a wrapped-around size. */
        exprLen = 0;
    }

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

    // 1. Target collection on stack: slot [coll]
    if (hasColon) {
        emitBytes(OP_BUILD_DICT, 0);
    } else {
        emitBytes(OP_BUILD_SET, 0);
    }
    addLocal((Token){.start = "", .length = 0});
    markInitialized();
    int collSlot = current->localCount - 1;

    // 2. Evaluate sequence expression -> stored in hidden slot (seq)
    parsePrecedence(PREC_OR);
    emitByte(OP_ITER);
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

    // Optional 'if' filter expression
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

    // Evaluate filter condition (if present); skip append if false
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

    // Push collection for mutation
    emitBytes(OP_GET_LOCAL, (uint8_t)collSlot);

    // Sub-lexer compile expression(s)
    char* exprStr = ALLOCATE(char, exprLen + 1);
    memcpy(exprStr, exprStart, exprLen);
    exprStr[exprLen] = '\0';

    Lexer innerLex = lexer;
    Token innerPrev = parser.previous;
    Token innerCurr = parser.current;

    initLexer(exprStr);
    lexer.parenDepth = 1; /* sub-lexed: suppress NEWLINE inside brackets */
    parser.current = scanToken();

    if (hasColon) {
        // Dict comprehension: {k: v for ...}
        expression(); // key
        consume(TOKEN_COLON, "Expected ':' in dict comprehension.");
        expression(); // value
        emitByte(OP_SET_INDEX_POP);
    } else {
        // Set comprehension: {expr for ...}
        expression(); // element
        Token addTok = {.start = "add", .length = 3};
        int addConst = identifierConstant(&addTok);
        emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, addConst);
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


/* Real lazy Python-style generator expression for:
 *     (expr for item in iterable if predicate)
 *     any(expr for item in iterable)
 * Unlike a list comprehension this compiles a nested isGenerator function
 * containing OP_YIELD and returns its suspended generator object.
 * The outermost iterable is evaluated once at generator creation time.
 */
bool generatorExpressionAhead(void) {
    Lexer savedLexer = lexer;
    Token savedCurrent = parser.current;
    Token savedPrevious = parser.previous;
    Token tok = savedCurrent;
    int depth = 0;
    bool found = false;
    while (tok.type != TOKEN_EOF) {
        if (depth == 0 && tok.type == TOKEN_FOR) { found = true; break; }
        if (depth == 0 && (tok.type == TOKEN_COMMA || tok.type == TOKEN_RPAREN ||
                           tok.type == TOKEN_COLON)) break;
        if (tok.type == TOKEN_LPAREN || tok.type == TOKEN_LBRACKET ||
            tok.type == TOKEN_LBRACE) depth++;
        else if (tok.type == TOKEN_RPAREN || tok.type == TOKEN_RBRACKET ||
                 tok.type == TOKEN_RBRACE) {
            if (depth == 0) break;
            depth--;
        }
        tok = scanToken();
    }
    lexer = savedLexer;
    parser.current = savedCurrent;
    parser.previous = savedPrevious;
    return found;
}

static void compileGeneratorSpan(const char* start, int length) {
    if (length <= 0 || length > 65536) {
        error("Expected expression in generator.");
        return;
    }
    char* buffer = ALLOCATE(char, length + 1);
    memcpy(buffer, start, length);
    buffer[length] = '\0';
    Lexer savedLexer = lexer;
    Token savedCurrent = parser.current, savedPrevious = parser.previous;
    initLexer(buffer);
    lexer.parenDepth = 1;
    parser.current = scanToken();
    expression();
    if (!check(TOKEN_EOF)) errorAtCurrent("Unexpected token in generator expression.");
    lexer = savedLexer;
    parser.current = savedCurrent;
    parser.previous = savedPrevious;
    FREE_ARRAY(char, buffer, length + 1);
}

void generatorExpression(void) {
    const char* elemStart = parser.current.start;
    int depth = 0;
    while (!check(TOKEN_EOF)) {
        if (check(TOKEN_FOR) && depth == 0) break;
        if (check(TOKEN_LPAREN) || check(TOKEN_LBRACKET) ||
            check(TOKEN_LBRACE)) depth++;
        else if (check(TOKEN_RPAREN) || check(TOKEN_RBRACKET) ||
                 check(TOKEN_RBRACE)) {
            if (depth == 0) break;
            depth--;
        }
        advance();
    }
    int elemLength = (int)(parser.previous.start + parser.previous.length - elemStart);
    if (elemLength < 0) elemLength = 0;
    consume(TOKEN_FOR, "Expected 'for' in generator expression.");

    Token targets[16];
    int targetCount = 0;
    int starIndex = -1;
    bool parens = match(TOKEN_LPAREN);
    bool brackets = !parens && match(TOKEN_LBRACKET);
    do {
        bool star = match(TOKEN_STAR);
        consume(TOKEN_IDENTIFIER, "Expected generator loop variable.");
        if (targetCount == 16) {
            error("Too many generator loop variables.");
            return;
        }
        if (star) {
            if (starIndex != -1) error("Multiple starred generator variables.");
            starIndex = targetCount;
        }
        targets[targetCount++] = parser.previous;
        if ((parens && check(TOKEN_RPAREN)) ||
            (brackets && check(TOKEN_RBRACKET))) break;
    } while (match(TOKEN_COMMA));
    if (parens) consume(TOKEN_RPAREN, "Expected ')' after generator variables.");
    if (brackets) consume(TOKEN_RBRACKET, "Expected ']' after generator variables.");
    consume(TOKEN_IN, "Expected 'in' in generator expression.");

    /* Evaluate iterable eagerly in enclosing scope (not in generator body).
     * The iterator is the single argument to the generated closure. */
    parsePrecedence(PREC_OR);
    emitByte(OP_ITER);

    const char* filterStart = NULL;
    int filterLength = 0;
    if (match(TOKEN_IF)) {
        filterStart = parser.current.start;
        int filterDepth = 0;
        while (!check(TOKEN_EOF)) {
            if (check(TOKEN_LPAREN) || check(TOKEN_LBRACKET) ||
                check(TOKEN_LBRACE)) filterDepth++;
            else if (check(TOKEN_RPAREN) || check(TOKEN_RBRACKET) ||
                     check(TOKEN_RBRACE)) {
                if (filterDepth == 0) break;
                filterDepth--;
            }
            advance();
        }
        filterLength = (int)(parser.previous.start + parser.previous.length - filterStart);
        if (filterLength < 0) filterLength = 0;
    }
    consume(TOKEN_RPAREN, "Expected ')' after generator expression.");

    Compiler gen;
    initCompiler(&gen, TYPE_FUNCTION);
    gen.function->name = copyString("<genexpr>", 9);
    gen.function->isGenerator = true;
    gen.function->arity = 1;
    beginScope();

    /* Slot 0: generator closure, slot 1: source collection argument. */
    Token hidden = {.start = "", .length = 0};
    addLocal(hidden);
    markInitialized();
    int seqSlot = current->localCount - 1;

    emitConstant(INT_VAL(0));
    addLocal(hidden);
    markInitialized();
    int idxSlot = current->localCount - 1;

    int varSlots[16];
    for (int t=0; t<targetCount; ++t) {
        emitByte(OP_NONE);
        addLocal(targets[t]);
        markInitialized();
        varSlots[t] = current->localCount - 1;
    }

    /* Cache len() once; seq can be a list, tuple, string or other indexable. */
    emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
    Token lenToken = {.start = "len", .length = 3};
    int lenConst = identifierConstant(&lenToken);
    emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, lenConst);
    emitByte(0);
    addLocal(hidden);
    markInitialized();
    int lenSlot = current->localCount - 1;

    int loopStart = currentChunk()->count;
    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitBytes(OP_GET_LOCAL, (uint8_t)lenSlot);
    emitByte(OP_LESS);
    int exitJump = emitJump(OP_JUMP_IF_FALSE);
    emitByte(OP_POP);

    emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitByte(OP_GET_INDEX);
    if (targetCount > 1 || starIndex != -1) {
        if (starIndex != -1) {
            emitBytes(OP_UNPACK_EX, (uint8_t)starIndex);
            emitByte((uint8_t)(targetCount - 1 - starIndex));
        } else {
            emitBytes(OP_UNPACK, (uint8_t)targetCount);
        }
        for (int t=0; t<targetCount; ++t) {
            emitBytes(OP_SET_LOCAL, (uint8_t)varSlots[t]);
            emitByte(OP_POP);
        }
    } else {
        emitBytes(OP_SET_LOCAL, (uint8_t)varSlots[0]);
        emitByte(OP_POP);
    }

    int skipYield = -1;
    if (filterStart) {
        compileGeneratorSpan(filterStart, filterLength);
        skipYield = emitJump(OP_JUMP_IF_FALSE);
        emitByte(OP_POP);
    }

    compileGeneratorSpan(elemStart, elemLength);
    emitByte(OP_YIELD);

    if (skipYield != -1) {
        int jumpAfterFilter = emitJump(OP_JUMP);
        patchJump(skipYield);
        emitByte(OP_POP);
        patchJump(jumpAfterFilter);
    }

    emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
    emitConstant(INT_VAL(1));
    emitByte(OP_ADD);
    emitBytes(OP_SET_LOCAL, (uint8_t)idxSlot);
    emitByte(OP_POP);
    emitLoop(loopStart);
    patchJump(exitJump);
    emitByte(OP_POP);

    ObjFunction* fn = endCompiler();
    push(OBJ_VAL(fn));
    int index = makeConstant(OBJ_VAL(fn));
    emitConstOp(OP_CLOSURE, OP_CLOSURE_16, index);
    for (int i=0; i<fn->upvalueCount; ++i) {
        emitByte(gen.upvalues[i].isLocal ? 1 : 0);
        emitByte(gen.upvalues[i].index);
    }
    pop();

    /* Stack before closure: [iterable]; reorder as [closure, iterable]. */
    emitByte(OP_SWAP);
    emitBytes(OP_CALL, 1);
}
