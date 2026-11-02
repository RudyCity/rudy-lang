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

    // Compile directly to OP_BUILD_LIST and append: cannot be broken by
    // user variables named list, and avoids a redundant generator object.
    generatorExpressionDelimited(TOKEN_RBRACKET);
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
        if (tok.type == TOKEN_LBRACE || tok.type == TOKEN_LBRACKET || tok.type == TOKEN_LPAREN) {
            depth++;
        } else if (tok.type == TOKEN_RBRACE || tok.type == TOKEN_RBRACKET || tok.type == TOKEN_RPAREN) {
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

    /* Direct collection bytecode; independent of shadowable builtin names. */
    generatorExpressionCollection(TOKEN_RBRACE, hasColon);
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
    while (length > 0 && (*start == 32 || *start == 9 || *start == 10 || *start == 13)) {
        ++start; --length;
    }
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


/* At most 6 clauses and 8 guards per clause: bound compiler stack storage
 * and avoid untrusted input causing unbounded nesting or parser allocations. */
#define RUDY_GEN_MAX_CLAUSES 6
#define RUDY_GEN_MAX_FILTERS 8
typedef struct {
    Token targets[16];
    int targetCount;
    int starIndex;
    const char* sourceStart;
    int sourceLength;
    const char* filters[RUDY_GEN_MAX_FILTERS];
    int filterLengths[RUDY_GEN_MAX_FILTERS];
    int filterCount;
    bool outerSource;
} RudyGenClause;

static int scanGeneratorFragment(const char** start, TokenType terminator,
                                 bool stopAtIf) {
    *start = parser.current.start;
    int depth = 0;
    const char* end = *start;
    while (!check(TOKEN_EOF)) {
        TokenType t = parser.current.type;
        if (depth == 0 && (t == TOKEN_FOR || t == terminator ||
                           (stopAtIf && t == TOKEN_IF))) break;
        if (t == TOKEN_LPAREN || t == TOKEN_LBRACKET || t == TOKEN_LBRACE) {
            ++depth;
        } else if (t == TOKEN_RPAREN || t == TOKEN_RBRACKET || t == TOKEN_RBRACE) {
            if (depth == 0) break;
            --depth;
        }
        end = parser.current.start + parser.current.length;
        advance();
    }
    if (end < *start) return 0;
    return (int)(end - *start);
}

/* collectionKind: 0 = lazy generator, 1 = list, 2 = set, 3 = dict. */
static void generatorExpressionImpl(TokenType terminator, int collectionKind) {
    bool dictElements = (collectionKind == 3);
    const char* elemStart = NULL;
    int elemLen = scanGeneratorFragment(&elemStart, terminator, false);
    if (!check(TOKEN_FOR)) errorAtCurrent("Expected 'for' in comprehension.");

    RudyGenClause clauses[RUDY_GEN_MAX_CLAUSES] = {0};
    int clauseCount = 0;
    bool outerPrepared = false;

    while (match(TOKEN_FOR)) {
        if (clauseCount >= RUDY_GEN_MAX_CLAUSES) {
            errorAtCurrent("Too many chained 'for' clauses.");
            return;
        }
        RudyGenClause* clause = &clauses[clauseCount];
        clause->starIndex = -1;
        bool parens = match(TOKEN_LPAREN);
        bool brackets = !parens && match(TOKEN_LBRACKET);
        do {
            bool star = match(TOKEN_STAR);
            if (!check(TOKEN_IDENTIFIER)) {
                errorAtCurrent("Expected generator loop variable.");
                return;
            }
            advance();
            if (clause->targetCount >= 16) {
                error("Too many generator loop variables.");
                return;
            }
            if (star) {
                if (clause->starIndex != -1) error("Multiple starred generator variables.");
                clause->starIndex = clause->targetCount;
            }
            clause->targets[clause->targetCount++] = parser.previous;
            if ((parens && check(TOKEN_RPAREN)) ||
                (brackets && check(TOKEN_RBRACKET))) break;
        } while (match(TOKEN_COMMA));
        if (parens) consume(TOKEN_RPAREN, "Expected ')' after generator variables.");
        if (brackets) consume(TOKEN_RBRACKET, "Expected ']' after generator variables.");
        consume(TOKEN_IN, "Expected 'in' in generator expression.");

        if (clauseCount == 0) {
            /* Python-like eager outer iterable evaluation at creation time. */
            parsePrecedence(PREC_OR);
            emitByte(OP_ITER);
            outerPrepared = true;
            clause->outerSource = true;
        } else {
            clause->sourceLength = scanGeneratorFragment(&clause->sourceStart,
                                                         terminator, true);
            if (clause->sourceLength <= 0) {
                errorAtCurrent("Expected iterable after 'in'.");
                return;
            }
        }

        while (match(TOKEN_IF)) {
            if (clause->filterCount == RUDY_GEN_MAX_FILTERS) {
                errorAtCurrent("Too many chained comprehension filters.");
                return;
            }
            int i = clause->filterCount++;
            clause->filterLengths[i] = scanGeneratorFragment(&clause->filters[i],
                                                              terminator, true);
            if (clause->filterLengths[i] <= 0) {
                errorAtCurrent("Expected predicate after 'if'.");
                return;
            }
        }
        ++clauseCount;
    }
    if (!outerPrepared || clauseCount == 0) {
        errorAtCurrent("Expected generator comprehension clause.");
        return;
    }
    if (elemLen <= 0) errorAtCurrent("Expected generator element expression.");
    if (!check(terminator)) {
        errorAtCurrent("Unexpected token after generator comprehension.");
        return;
    }
    advance(); /* consume ')' or ']' */

    Compiler gen;
    initCompiler(&gen, TYPE_FUNCTION);
    gen.function->name = copyString("<genexpr>", 9);
    gen.function->isGenerator = (collectionKind == 0);
    gen.function->arity = 1;
    beginScope();

    Token hidden = {.start = "", .length = 0};
    /* slot 0 is implicit closure; slot 1 is outer iterable argument. */
    addLocal(hidden);
    markInitialized();
    int outerSeqSlot = current->localCount - 1;

    int collectionSlot = -1;
    if (collectionKind) {
        emitBytes(collectionKind == 1 ? OP_BUILD_LIST :
                  collectionKind == 2 ? OP_BUILD_SET : OP_BUILD_DICT, 0);
        addLocal(hidden);
        markInitialized();
        collectionSlot = current->localCount - 1;
    }

    typedef struct {
        int loopStart;
        int exitJump;
        int idxSlot;
        int filterJumps[RUDY_GEN_MAX_FILTERS];
        int filterCount;
    } RudyGenLoop;
    RudyGenLoop loops[RUDY_GEN_MAX_CLAUSES] = {0};

    for (int c = 0; c < clauseCount; ++c) {
        RudyGenClause* clause = &clauses[c];
        RudyGenLoop* loop = &loops[c];
        beginScope();
        int seqSlot = outerSeqSlot;
        if (!clause->outerSource) {
            compileGeneratorSpan(clause->sourceStart, clause->sourceLength);
            emitByte(OP_ITER);
            addLocal(hidden); markInitialized();
            seqSlot = current->localCount - 1;
        }

        emitConstant(INT_VAL(0));
        addLocal(hidden); markInitialized();
        loop->idxSlot = current->localCount - 1;

        int slots[16];
        for (int t=0; t<clause->targetCount; ++t) {
            emitByte(OP_NONE);
            addLocal(clause->targets[t]); markInitialized();
            slots[t] = current->localCount - 1;
        }

        emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
        Token lenToken = {.start = "len", .length = 3};
        int lenConst = identifierConstant(&lenToken);
        emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, lenConst);
        emitByte(0);
        addLocal(hidden); markInitialized();
        int lenSlot = current->localCount - 1;

        loop->loopStart = currentChunk()->count;
        emitBytes(OP_GET_LOCAL, (uint8_t)loop->idxSlot);
        emitBytes(OP_GET_LOCAL, (uint8_t)lenSlot);
        emitByte(OP_LESS);
        loop->exitJump = emitJump(OP_JUMP_IF_FALSE);
        emitByte(OP_POP);

        emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
        emitBytes(OP_GET_LOCAL, (uint8_t)loop->idxSlot);
        emitByte(OP_GET_INDEX);
        if (clause->targetCount > 1 || clause->starIndex != -1) {
            if (clause->starIndex != -1) {
                emitBytes(OP_UNPACK_EX, (uint8_t)clause->starIndex);
                emitByte((uint8_t)(clause->targetCount - 1 - clause->starIndex));
            } else {
                emitBytes(OP_UNPACK, (uint8_t)clause->targetCount);
            }
            for (int t=0; t<clause->targetCount; ++t) {
                emitBytes(OP_SET_LOCAL, (uint8_t)slots[t]);
                emitByte(OP_POP);
            }
        } else {
            emitBytes(OP_SET_LOCAL, (uint8_t)slots[0]);
            emitByte(OP_POP);
        }

        for (int i=0; i<clause->filterCount; ++i) {
            compileGeneratorSpan(clause->filters[i], clause->filterLengths[i]);
            loop->filterJumps[loop->filterCount++] = emitJump(OP_JUMP_IF_FALSE);
            emitByte(OP_POP);
        }
    }

    if (collectionKind) {
        emitBytes(OP_GET_LOCAL, (uint8_t)collectionSlot);
    }
    if (dictElements) {
        /* Find the first top-level ':' in a dict comprehension element.
         * Use the token scanner (not strchr) to avoid string-literal colons. */
        Lexer savedLexer = lexer;
        Token savedCurrent = parser.current, savedPrev = parser.previous;
        char* probe = ALLOCATE(char, elemLen + 1);
        memcpy(probe, elemStart, elemLen);
        probe[elemLen] = '\0';
        initLexer(probe);
        parser.current = scanToken();
        int nesting = 0;
        const char* colon = NULL;
        while (!check(TOKEN_EOF)) {
            TokenType ty = parser.current.type;
            if (ty == TOKEN_COLON && nesting == 0) {
                colon = parser.current.start;
                break;
            }
            if (ty == TOKEN_LPAREN || ty == TOKEN_LBRACKET ||
                ty == TOKEN_LBRACE) ++nesting;
            else if (ty == TOKEN_RPAREN || ty == TOKEN_RBRACKET ||
                     ty == TOKEN_RBRACE) --nesting;
            advance();
        }
        int keyLen = colon ? (int)(colon - probe) : 0;
        int valLen = colon ? elemLen - keyLen - 1 : 0;
        lexer = savedLexer;
        parser.current = savedCurrent;
        parser.previous = savedPrev;
        FREE_ARRAY(char, probe, elemLen + 1);
        if (!colon || keyLen <= 0 || valLen <= 0) {
            errorAtCurrent("Expected 'key: value' in dict comprehension.");
        } else {
            compileGeneratorSpan(elemStart, keyLen);
            compileGeneratorSpan(elemStart + keyLen + 1, valLen);
            emitByte(OP_SET_INDEX_POP);
        }
    } else {
        compileGeneratorSpan(elemStart, elemLen);
        if (collectionKind == 1 || collectionKind == 2) {
            Token method = collectionKind == 1
                ? (Token){.start = "append", .length = 6}
                : (Token){.start = "add", .length = 3};
            int index = identifierConstant(&method);
            emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, index);
            emitByte(1);
            emitByte(OP_POP);
        } else {
            emitByte(OP_YIELD);
            /* Generator comprehension yields a statement-like value;
               discard the None/send(value) supplied on resume. */
            emitByte(OP_POP);
        }
    }

    /* Unwind inner loops first. A failed filter jumps to this clause's
     * increment, never into the next (inner) loop. */
    for (int c=clauseCount-1; c>=0; --c) {
        RudyGenLoop* loop = &loops[c];
        if (loop->filterCount) {
            int skip = emitJump(OP_JUMP);
            for (int i=0; i<loop->filterCount; ++i) {
                patchJump(loop->filterJumps[i]);
            }
            emitByte(OP_POP);
            patchJump(skip);
        }
        emitBytes(OP_GET_LOCAL, (uint8_t)loop->idxSlot);
        emitConstant(INT_VAL(1));
        emitByte(OP_ADD);
        emitBytes(OP_SET_LOCAL, (uint8_t)loop->idxSlot);
        emitByte(OP_POP);
        emitLoop(loop->loopStart);
        patchJump(loop->exitJump);
        emitByte(OP_POP);
        endScope();
    }

    if (collectionKind) {
        emitBytes(OP_GET_LOCAL, (uint8_t)collectionSlot);
        emitByte(OP_RETURN);
    }

    ObjFunction* fn = endCompiler();
    push(OBJ_VAL(fn));
    int index = makeConstant(OBJ_VAL(fn));
    emitConstOp(OP_CLOSURE, OP_CLOSURE_16, index);
    for (int i=0; i<fn->upvalueCount; ++i) {
        emitByte(gen.upvalues[i].isLocal ? 1 : 0);
        emitByte(gen.upvalues[i].index);
    }
    pop();
    emitByte(OP_SWAP);
    emitBytes(OP_CALL, 1);
}

void generatorExpressionDelimited(TokenType terminator) {
    generatorExpressionImpl(terminator, terminator == TOKEN_RBRACKET ? 1 : 0);
}

void generatorExpressionCollection(TokenType terminator, bool dictElements) {
    generatorExpressionImpl(terminator, dictElements ? 3 : 2);
}

void generatorExpression(void) {
    generatorExpressionImpl(TOKEN_RPAREN, 0);
}
