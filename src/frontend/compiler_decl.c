#include "rudy/frontend/compiler_internal.h"
#include "rudy/runtime/vm.h"

void block(void) {
    if (match(TOKEN_NEWLINE)) {
        consume(TOKEN_INDENT, "Expected indented block after ':'.");
        while (!check(TOKEN_DEDENT) && !check(TOKEN_EOF)) {
            while (match(TOKEN_SEMICOLON) || match(TOKEN_NEWLINE));
            if (check(TOKEN_DEDENT) || check(TOKEN_EOF)) break;
            declaration();
            while (match(TOKEN_SEMICOLON) || match(TOKEN_NEWLINE));
        }
        consume(TOKEN_DEDENT, "Expected unindent after block.");
    } else {
        /* KI-23: a one-line suite must stop at the end of its line.
         * statement() consumes the line's trailing NEWLINE, so the loop's
         * NEWLINE/DEDENT/EOF checks never fired for the FOLLOWING line's
         * statements and they were compiled INTO the then-branch (a false
         * condition then silently skipped the rest of the script). Stop as
         * soon as the parser crosses to another source line; same-line
         * ';'-separated statements still belong to the suite. */
        int bodyLine = parser.current.line;
        for (;;) {
            statement();
            while (match(TOKEN_SEMICOLON));
            if (check(TOKEN_NEWLINE) || check(TOKEN_DEDENT) || check(TOKEN_EOF)) break;
            if (parser.current.line != bodyLine) break;
        }
    }
}

#define MAX_PRESCAN_LOCALS 256

static void addLocalCandidate(Token* name, Token candidateNames[], int* candidateCount,
                              Token explicitGlobals[], int explicitGlobalCount) {
    for (int g = 0; g < explicitGlobalCount; g++) {
        if (explicitGlobals[g].length == name->length &&
            memcmp(explicitGlobals[g].start, name->start, name->length) == 0) {
            return;
        }
    }
    if (resolveLocal(current, name) == -1) {
        for (int c = 0; c < *candidateCount; c++) {
            if (candidateNames[c].length == name->length &&
                memcmp(candidateNames[c].start, name->start, name->length) == 0) {
                return;
            }
        }
        if (*candidateCount < MAX_PRESCAN_LOCALS) {
            candidateNames[(*candidateCount)++] = *name;
        }
    }
}

static void preScanFunctionLocals(void) {
    Lexer savedLexer = lexer;
    Parser savedParser = parser;

    Token candidateNames[MAX_PRESCAN_LOCALS];
    int candidateCount = 0;

    Token explicitGlobals[32];
    int explicitGlobalCount = 0;

    int indentDepth = 0;
    int nestedScopeDepth = 0;
    bool pendingNestedScope = false;
    int parenDepth = 0;
    bool isSingleLine = (parser.current.type != TOKEN_NEWLINE);

    Token stmtLhsTokens[128];
    int stmtLhsCount = 0;

    Token curr = parser.current;

    for (;;) {
        if (curr.type == TOKEN_EOF) break;

        if (isSingleLine) {
            if (curr.type == TOKEN_NEWLINE) break;
        } else {
            if (curr.type == TOKEN_INDENT) {
                indentDepth++;
                if (pendingNestedScope) {
                    nestedScopeDepth++;
                    pendingNestedScope = false;
                }
            } else if (curr.type == TOKEN_DEDENT) {
                if (nestedScopeDepth > 0) {
                    nestedScopeDepth--;
                }
                pendingNestedScope = false;
                indentDepth--;
                if (indentDepth <= 0) break;
            }
        }

        // Track parentheses, brackets, and braces to ignore keyword arguments in calls
        if (curr.type == TOKEN_LPAREN || curr.type == TOKEN_LBRACKET || curr.type == TOKEN_LBRACE) {
            parenDepth++;
        } else if (curr.type == TOKEN_RPAREN || curr.type == TOKEN_RBRACKET || curr.type == TOKEN_RBRACE) {
            if (parenDepth > 0) parenDepth--;
        }

        if (curr.type == TOKEN_DEF || curr.type == TOKEN_CLASS) {
            pendingNestedScope = true;
        }

        bool inOuterFunction = (nestedScopeDepth == 0 && !pendingNestedScope);

        if (inOuterFunction && curr.type == TOKEN_GLOBAL) {
            for (;;) {
                curr = scanToken();
                if (curr.type == TOKEN_IDENTIFIER) {
                    if (explicitGlobalCount < 32) {
                        explicitGlobals[explicitGlobalCount++] = curr;
                    }
                }
                if (curr.type == TOKEN_COMMA) continue;
                break;
            }
        }

        if (inOuterFunction && curr.type == TOKEN_FOR) {
            for (;;) {
                curr = scanToken();
                if (curr.type == TOKEN_EOF || curr.type == TOKEN_NEWLINE) break;
                if (curr.type == TOKEN_IN) break;
                if (curr.type == TOKEN_IDENTIFIER) {
                    addLocalCandidate(&curr, candidateNames, &candidateCount,
                                      explicitGlobals, explicitGlobalCount);
                }
            }
            stmtLhsCount = 0;
        }

        if (inOuterFunction && curr.type == TOKEN_WALRUS) {
            if (stmtLhsCount > 0 && stmtLhsTokens[stmtLhsCount - 1].type == TOKEN_IDENTIFIER) {
                addLocalCandidate(&stmtLhsTokens[stmtLhsCount - 1], candidateNames, &candidateCount,
                                  explicitGlobals, explicitGlobalCount);
            }
        }

        if (curr.type == TOKEN_NEWLINE || curr.type == TOKEN_SEMICOLON) {
            stmtLhsCount = 0;
        } else if (inOuterFunction && parenDepth == 0 && (curr.type == TOKEN_EQUAL || curr.type == TOKEN_WALRUS)) {
            // Check collected statement LHS tokens at top statement level
            int callIndexDepth = 0;
            for (int k = 0; k < stmtLhsCount; k++) {
                if ((stmtLhsTokens[k].type == TOKEN_LPAREN || stmtLhsTokens[k].type == TOKEN_LBRACKET) &&
                    k > 0 && stmtLhsTokens[k - 1].type == TOKEN_IDENTIFIER) {
                    callIndexDepth++;
                } else if (stmtLhsTokens[k].type == TOKEN_RPAREN || stmtLhsTokens[k].type == TOKEN_RBRACKET) {
                    if (callIndexDepth > 0) callIndexDepth--;
                } else if (callIndexDepth == 0 && stmtLhsTokens[k].type == TOKEN_IDENTIFIER) {
                    bool precededByBad = (k > 0 && (stmtLhsTokens[k - 1].type == TOKEN_DOT ||
                                                    stmtLhsTokens[k - 1].type == TOKEN_DEF ||
                                                    stmtLhsTokens[k - 1].type == TOKEN_CLASS));
                    bool followedByBad = (k + 1 < stmtLhsCount && (stmtLhsTokens[k + 1].type == TOKEN_DOT ||
                                                                  stmtLhsTokens[k + 1].type == TOKEN_LPAREN ||
                                                                  stmtLhsTokens[k + 1].type == TOKEN_LBRACKET));
                    if (!precededByBad && !followedByBad) {
                        addLocalCandidate(&stmtLhsTokens[k], candidateNames, &candidateCount,
                                          explicitGlobals, explicitGlobalCount);
                    }
                }
            }
            stmtLhsCount = 0;
        } else {
            if (stmtLhsCount < 128) {
                stmtLhsTokens[stmtLhsCount++] = curr;
            }
        }

        curr = scanToken();
    }

    lexer = savedLexer;
    parser = savedParser;

    for (int g = 0; g < explicitGlobalCount; g++) {
        if (current->explicitGlobalCount < 32) {
            current->explicitGlobals[current->explicitGlobalCount++] = explicitGlobals[g];
        }
    }

    for (int i = 0; i < candidateCount; i++) {
        /* Python scope pre-scan reserves all local slots before evaluating
           the body. A read before assignment raises UnboundLocalError,
           not None and not an accidental global lookup. */
        emitByte(current->strictPython ? OP_UNBOUND : OP_NONE);
        declareVariable(&candidateNames[i]);
        markInitialized();
    }
}

bool parseDefaultLiteral(Value* outVal) {
    bool isNeg = false;
    if (match(TOKEN_MINUS)) isNeg = true;
    else if (match(TOKEN_PLUS)) isNeg = false;

    if (match(TOKEN_INT)) {
        char buf[128];
        int len = parser.previous.length;
        if (len >= 127) len = 127;
        int j = 0;
        for (int i = 0; i < len; i++) {
            if (parser.previous.start[i] != '_') buf[j++] = parser.previous.start[i];
        }
        buf[j] = '\0';
        int64_t val = 0;
        if (buf[0] == '0' && (buf[1] == 'o' || buf[1] == 'O')) {
            val = (int64_t)strtoll(buf + 2, NULL, 8);
        } else if (buf[0] == '0' && (buf[1] == 'b' || buf[1] == 'B')) {
            val = (int64_t)strtoll(buf + 2, NULL, 2);
        } else {
            val = (int64_t)strtoll(buf, NULL, 0);
        }
        if (isNeg) val = -val;
        *outVal = INT_VAL(val);
        return true;
    } else if (match(TOKEN_FLOAT)) {
        char buf[128];
        int len = parser.previous.length;
        if (len >= 127) len = 127;
        int j = 0;
        for (int i = 0; i < len; i++) {
            if (parser.previous.start[i] != '_') buf[j++] = parser.previous.start[i];
        }
        buf[j] = '\0';
        double val = strtod(buf, NULL);
        if (isNeg) val = -val;
        *outVal = FLOAT_VAL(val);
        return true;
    }

    if (isNeg) {
        errorAtCurrent("Cannot negate non-numeric default value.");
        return false;
    }

    if (match(TOKEN_STRING)) {
        const char* raw = parser.previous.start;
        int rawLen = parser.previous.length;
        bool isRaw = false;
        int offset = 0;
        if (rawLen >= 3 && ((raw[0] == 'r' || raw[0] == 'R') && (raw[1] == 'b' || raw[1] == 'B'))) {
            isRaw = true;
            offset = 2;
        } else if (rawLen >= 3 && ((raw[0] == 'b' || raw[0] == 'B') && (raw[1] == 'r' || raw[1] == 'R'))) {
            isRaw = true;
            offset = 2;
        } else if (rawLen >= 2 && (raw[0] == 'r' || raw[0] == 'R')) {
            isRaw = true;
            offset = 1;
        } else if (rawLen >= 2 && (raw[0] == 'b' || raw[0] == 'B')) {
            isRaw = false;
            offset = 1;
        }
        raw += offset;
        rawLen -= offset;
        int quoteLen = 1;
        if (rawLen >= 6 && (raw[0] == raw[1] && raw[1] == raw[2])) {
            quoteLen = 3;
        }
        const char* content = raw + quoteLen;
        int contentLen = rawLen - 2 * quoteLen;
        if (contentLen < 0) contentLen = 0;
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
                    case 'x': {
                        if (i + 2 < contentLen) {
                            char h1 = content[i + 1];
                            char h2 = content[i + 2];
                            int v1 = (h1 >= '0' && h1 <= '9') ? (h1 - '0') : ((h1 >= 'a' && h1 <= 'f') ? (h1 - 'a' + 10) : ((h1 >= 'A' && h1 <= 'F') ? (h1 - 'A' + 10) : -1));
                            int v2 = (h2 >= '0' && h2 <= '9') ? (h2 - '0') : ((h2 >= 'a' && h2 <= 'f') ? (h2 - 'a' + 10) : ((h2 >= 'A' && h2 <= 'F') ? (h2 - 'A' + 10) : -1));
                            if (v1 >= 0 && v2 >= 0) {
                                buffer[outLen++] = (char)((v1 << 4) | v2);
                                i += 2;
                                break;
                            }
                        }
                        buffer[outLen++] = '\\';
                        buffer[outLen++] = 'x';
                        break;
                    }
                    default: buffer[outLen++] = content[i]; break;
                }
            } else {
                buffer[outLen++] = content[i];
            }
        }
        buffer[outLen] = '\0';
        *outVal = OBJ_VAL(takeString(buffer, outLen));
        return true;
    } else if (match(TOKEN_TRUE)) {
        *outVal = BOOL_VAL(true);
        return true;
    } else if (match(TOKEN_FALSE)) {
        *outVal = BOOL_VAL(false);
        return true;
    } else if (match(TOKEN_NONE)) {
        *outVal = NONE_VAL;
        return true;
    } else if (match(TOKEN_LPAREN)) {
        // Tuple default: (), (x,), or (x, y, ...)
        if (match(TOKEN_RPAREN)) {
            *outVal = OBJ_VAL(newList());
            return true;
        }
        Value first = NONE_VAL;
        if (!parseDefaultLiteral(&first)) return false;
        if (match(TOKEN_COMMA)) {
            ObjList* list = newList();
            push(OBJ_VAL(list)); // Anchor from GC
            writeValueArray(&list->items, first);
            if (IS_OBJ(first)) gcWriteBarrier((Obj*)list, first);
            while (!check(TOKEN_RPAREN) && !check(TOKEN_EOF)) {
                Value elem = NONE_VAL;
                if (!parseDefaultLiteral(&elem)) {
                    pop();
                    return false;
                }
                writeValueArray(&list->items, elem);
                if (IS_OBJ(elem)) gcWriteBarrier((Obj*)list, elem);
                if (!match(TOKEN_COMMA)) break;
            }
            consume(TOKEN_RPAREN, "Expected ')' after tuple default values.");
            pop();
            *outVal = OBJ_VAL(list);
            return true;
        } else {
            consume(TOKEN_RPAREN, "Expected ')' after parenthesized default value.");
            *outVal = first;
            return true;
        }
    } else if (match(TOKEN_LBRACKET)) {
        // List default: [] or [x, y, ...]
        ObjList* list = newList();
        push(OBJ_VAL(list)); // Anchor from GC
        if (!check(TOKEN_RBRACKET)) {
            do {
                if (check(TOKEN_RBRACKET)) break;
                Value elem = NONE_VAL;
                if (!parseDefaultLiteral(&elem)) {
                    pop();
                    return false;
                }
                writeValueArray(&list->items, elem);
                if (IS_OBJ(elem)) gcWriteBarrier((Obj*)list, elem);
            } while (match(TOKEN_COMMA));
        }
        consume(TOKEN_RBRACKET, "Expected ']' after list default values.");
        pop();
        *outVal = OBJ_VAL(list);
        return true;
    } else if (match(TOKEN_LBRACE)) {
        // Dict default: {} or {key: val, ...}
        ObjDict* dict = newDict();
        push(OBJ_VAL(dict)); // Anchor from GC
        if (!check(TOKEN_RBRACE)) {
            do {
                if (check(TOKEN_RBRACE)) break;
                Value key = NONE_VAL;
                if (!parseDefaultLiteral(&key)) {
                    pop();
                    return false;
                }
                push(key); // Anchor key from GC while parsing val
                consume(TOKEN_COLON, "Expected ':' after key in default dict.");
                Value val = NONE_VAL;
                if (!parseDefaultLiteral(&val)) {
                    pop();
                    pop();
                    return false;
                }
                pop(); // pop key
                dictSet(dict, key, val);
            } while (match(TOKEN_COMMA));
        }
        consume(TOKEN_RBRACE, "Expected '}' after dict default entries.");
        pop();
        *outVal = OBJ_VAL(dict);
        return true;
    }

    errorAtCurrent("Only literals (numbers, strings, booleans, None, tuples, lists, dicts) supported as default parameter values.");
    return false;
}

static void parseTypeTerm(void) {
    if (check(TOKEN_IDENTIFIER) || check(TOKEN_NONE) || check(TOKEN_STRING)) {
        advance();
        while (match(TOKEN_DOT)) {
            if (check(TOKEN_IDENTIFIER)) {
                advance();
            }
        }
    } else if (match(TOKEN_LPAREN)) {
        int pDepth = 1;
        while (pDepth > 0 && !check(TOKEN_EOF)) {
            if (check(TOKEN_LPAREN)) pDepth++;
            else if (check(TOKEN_RPAREN)) pDepth--;
            advance();
        }
    } else {
        errorAtCurrent("Expected type in annotation.");
        return;
    }

    if (match(TOKEN_LBRACKET)) {
        int depth = 1;
        while (depth > 0 && !check(TOKEN_EOF)) {
            if (check(TOKEN_LBRACKET)) {
                depth++;
            } else if (check(TOKEN_RBRACKET)) {
                depth--;
            }
            advance();
        }
    }
}

void parseTypeAnnotation(void) {
    do {
        parseTypeTerm();
    } while (match(TOKEN_PIPE));
}

void function(FunctionType type) {
    Compiler compiler;
    /* KI-28 (Task 37): at entry parser.previous is the function/method
     * NAME token, which always sits on the def line; without this
     * capture the closure emit after the body would be stamped with
     * the line past the body (KI-28). */
    int declLine = parser.previous.line;
    initCompiler(&compiler, type);
    /* KI-19: class-body methods store self implicitly (slots[0]);
     * plain functions keep the explicit-self arity convention. */
    compiler.function->includesSelf =
        (type == TYPE_METHOD || type == TYPE_INITIALIZER) ? false : true;
    beginScope();

    consume(TOKEN_LPAREN, "Expected '(' after function name.");
    if (!check(TOKEN_RPAREN)) {
        bool isFirst = true;
        bool hasBareStar = false;
        bool hasSeenDefault = false;
        do {
            if (check(TOKEN_RPAREN)) break;

            bool isVarargs = false;
            bool isKwargs = false;
            if (match(TOKEN_SLASH)) {
                if (current->function->posOnlyCount > 0) {
                    errorAtCurrent("Duplicate '/' in parameter list.");
                    current = current->enclosing;
                    return;
                }
                if (current->function->hasVarargs || current->function->hasKwargs || hasBareStar) {
                    errorAtCurrent("'/' must be ahead of '*' or '**'.");
                    current = current->enclosing;
                    return;
                }
                if (current->function->arity == 0) {
                    errorAtCurrent("'/' must follow at least one positional parameter.");
                    current = current->enclosing;
                    return;
                }
                current->function->posOnlyCount = current->function->arity;
                isFirst = false;
                continue;
            } else if (match(TOKEN_STAR_STAR)) {
                if (current->function->hasKwargs) {
                    errorAtCurrent("Duplicate '**' in parameter list.");
                    current = current->enclosing;
                    return;
                }
                isKwargs = true;
                current->function->hasKwargs = true;
            } else if (match(TOKEN_STAR)) {
                if (!check(TOKEN_IDENTIFIER)) {
                    if (hasBareStar) {
                        errorAtCurrent("Duplicate '*' in parameter list.");
                        current = current->enclosing;
                        return;
                    }
                    if (current->function->hasVarargs) {
                        errorAtCurrent("'*' not allowed after *args.");
                        current = current->enclosing;
                        return;
                    }
                    if (check(TOKEN_RPAREN)) {
                        errorAtCurrent("Named arguments must follow bare '*'.");
                        current = current->enclosing;
                        return;
                    }
                    hasBareStar = true;
                    isFirst = false;
                    continue;
                }
                if (hasBareStar) {
                    errorAtCurrent("*args not allowed after bare '*'.");
                    current = current->enclosing;
                    return;
                }
                isVarargs = true;
                current->function->hasVarargs = true;
            }

            if (current->function->hasKwargs && !isKwargs) {
                errorAtCurrent("parameters cannot follow var-keyword parameter");
                current = current->enclosing;
                return;
            }

            consume(TOKEN_IDENTIFIER, "Expected parameter name.");
            Token paramName = parser.previous;

            // Optional type hint: param: type, param: List[Dict[str, Any]], param: int | None
            if (match(TOKEN_COLON)) {
                parseTypeAnnotation();
            }

            if (isFirst && (type == TYPE_METHOD || type == TYPE_INITIALIZER)) {
                current->locals[0].name = paramName;
                isFirst = false;
                continue;
            }
            isFirst = false;

            // Optional default value: = 10, = "abc", = True, = None, = (0.9, 0.95), = [1, 2]
            bool hasDefault = false;
            if (!isVarargs && !isKwargs && match(TOKEN_EQUAL)) {
                hasDefault = true;
                Value defaultVal = NONE_VAL;
                if (!parseDefaultLiteral(&defaultVal)) {
                    current = current->enclosing;
                    return;
                }
                if (current->function->defaultCount < MAX_FUNCTION_PARAMS) {
                    current->function->defaults[current->function->defaultCount++] = defaultVal;
                } else {
                    errorAtCurrent("Exceeded maximum parameter defaults limit (128).");
                    current = current->enclosing;
                    return;
                }
            }

            // Parameter ordering rule:
            // Positional parameters cannot follow a parameter with a default value.
            // (Keyword-only parameters following bare '*' or '*args' are exempt).
            if (!isVarargs && !isKwargs && !hasBareStar && !current->function->hasVarargs) {
                if (hasDefault) {
                    hasSeenDefault = true;
                } else if (hasSeenDefault) {
                    errorAt(&paramName, "parameter without a default follows parameter with a default");
                    current = current->enclosing;
                    return;
                }
            }

            if (current->function->paramNameCount < MAX_FUNCTION_PARAMS) {
                current->function->paramNames[current->function->paramNameCount++] =
                    compilerInternIdentifier(&paramName);
            } else {
                errorAtCurrent("Exceeded maximum parameter limit (128).");
                current = current->enclosing;
                return;
            }

            current->function->arity++;
            if (current->function->arity > 255) {
                errorAtCurrent("Can't have more than 255 parameters.");
            }
            declareVariable(&paramName);
            markInitialized();
        } while (match(TOKEN_COMMA));
    }
    consume(TOKEN_RPAREN, "Expected ')' after parameters.");
    int extraVarCount = (current->function->hasVarargs ? 1 : 0) + (current->function->hasKwargs ? 1 : 0);
    int posCount = current->function->arity - extraVarCount;
    current->function->minArity = posCount - current->function->defaultCount;
    if (current->function->minArity < 0) current->function->minArity = 0;

    // Optional return type annotation: -> int, -> List[Dict[str, Any]], -> None, -> int | None
    if (match(TOKEN_ARROW)) {
        parseTypeAnnotation();
    }

    consume(TOKEN_COLON, "Expected ':' before function body.");

    preScanFunctionLocals();

    block();

    ObjFunction* function = endCompiler();
    push(OBJ_VAL(function));
    int constIdx = makeConstant(OBJ_VAL(function));
    /* KI-28 (Task 37): stamp the closure with the def-site line. */
    emitConstOpAtLine(declLine, OP_CLOSURE, OP_CLOSURE_16, constIdx);

    for (int i = 0; i < function->upvalueCount; i++) {
        emitByteAtLine(declLine, compiler.upvalues[i].isLocal ? 1 : 0);
        emitByteAtLine(declLine, compiler.upvalues[i].index);
    }
    pop();
}

void method(void) {
    consume(TOKEN_IDENTIFIER, "Expected method name.");
    int methodLine = parser.previous.line; /* KI-28 (Task 37) */
    int constant = identifierConstant(&parser.previous);

    FunctionType type = TYPE_METHOD;
    if (parser.previous.length == 8 && memcmp(parser.previous.start, "__init__", 8) == 0) {
        type = TYPE_INITIALIZER;
    }

    function(type);
    emitConstOpAtLine(methodLine, OP_METHOD, OP_METHOD_16, constant); /* KI-28 (Task 37) */
}

void classDeclaration(void) {
    consume(TOKEN_IDENTIFIER, "Expected class name.");
    Token className = parser.previous;
    int nameConstant = identifierConstant(&className);
    declareVariable(&className);

    emitConstOp(OP_CLASS, OP_CLASS_16, nameConstant);
    if (current->scopeDepth > 0) {
        markInitialized();
    } else {
        emitConstOp(OP_DEFINE_GLOBAL, OP_DEFINE_GLOBAL_16, nameConstant);
        namedVariable(className, false);
    }

    ClassCompiler classCompiler;
    classCompiler.hasSuperclass = false;
    classCompiler.enclosing = currentClass;
    classCompiler.name = className;
    classCompiler.methodCount = 0;
    currentClass = &classCompiler;

    // Inheritance: class Dog(Animal, Pet):
    int baseCount = 0;
    if (match(TOKEN_LPAREN)) {
        if (!check(TOKEN_RPAREN)) {
            do {
                if (baseCount >= 255) {
                    error("Too many superclasses.");
                }
                consume(TOKEN_IDENTIFIER, "Expected superclass name.");
                variable(false);
                while (match(TOKEN_DOT)) {
                    consume(TOKEN_IDENTIFIER, "Expected property name after '.'.");
                    int propName = identifierConstant(&parser.previous);
                    emitConstOp(OP_GET_PROPERTY, OP_GET_PROPERTY_16, propName);
                }
                if (identifiersEqual(&className, &parser.previous)) {
                    error("A class can't inherit from itself.");
                }
                baseCount++;
            } while (match(TOKEN_COMMA));
        }
        consume(TOKEN_RPAREN, "Expected ')' after superclass list.");
        
        if (baseCount > 0) {
            beginScope();
            addLocal((Token){.start = "super", .length = 5});
            markInitialized();
            
            namedVariable(className, false);
            emitBytes(OP_INHERIT, (uint8_t)baseCount);
            classCompiler.hasSuperclass = true;
        }
    }

    /* The class object is already at the top of the VM stack. Unlike Rudy
       .rdy classes, Python classes without an explicit base must inherit
       from the real builtin object root, including in __mro__. */
    if (baseCount == 0 && current->strictPython) {
        emitBytes(OP_INHERIT, 0);
    }

    namedVariable(className, false);
    consume(TOKEN_COLON, "Expected ':' after class declaration.");

    // Class body block
    if (match(TOKEN_NEWLINE)) {
        consume(TOKEN_INDENT, "Expected indented block for class body.");
        while (!check(TOKEN_DEDENT) && !check(TOKEN_EOF)) {
            if (match(TOKEN_AT)) {
                // Method decorators: @property, @radius.setter, etc.
                int decCount = 0;
                int propActionConst = -1;
                do {
                    bool isClassMember = false;
                    if (check(TOKEN_IDENTIFIER)) {
                        Token ident = parser.current;
                        for (int m = 0; m < classCompiler.methodCount; m++) {
                            if (identifiersEqual(&ident, &classCompiler.methods[m])) {
                                isClassMember = true;
                                break;
                            }
                        }
                    }

                    if (isClassMember) {
                        advance();
                        Token memberToken = parser.previous;
                        consume(TOKEN_DOT, "Expected '.' after member name in decorator.");
                        consume(TOKEN_IDENTIFIER, "Expected modifier name (e.g. 'setter', 'deleter') after '.'.");
                        Token actionToken = parser.previous;
                        namedVariable(className, false);
                        emitConstOp(OP_GET_PROPERTY, OP_GET_PROPERTY_16, identifierConstant(&memberToken));
                        propActionConst = identifierConstant(&actionToken);
                    } else {
                        expression();
                        decCount++;
                    }
                    while (match(TOKEN_NEWLINE));
                } while (match(TOKEN_AT));

                consume(TOKEN_DEF, "Expected 'def' after decorator.");
                consume(TOKEN_IDENTIFIER, "Expected method name.");
                Token methodName = parser.previous;
                if (classCompiler.methodCount < 64) {
                    classCompiler.methods[classCompiler.methodCount++] = methodName;
                }
                int constant = identifierConstant(&methodName);
                int methodLine = methodName.line; /* KI-28 (Task 37) */

                function(TYPE_METHOD);
                if (propActionConst != -1) {
                    if (propActionConst <= UINT8_MAX) {
                        emitBytes(OP_INVOKE, (uint8_t)propActionConst);
                    } else {
                        emitByte(OP_INVOKE_16);
                        emitByte((uint8_t)((propActionConst >> 8) & 0xff));
                        emitByte((uint8_t)(propActionConst & 0xff));
                    }
                    emitByte(1);
                } else {
                    for (int i = 0; i < decCount; i++) {
                        emitBytes(OP_CALL, 1);
                    }
                }
                emitConstOpAtLine(methodLine, OP_METHOD, OP_METHOD_16, constant); /* KI-28 (Task 37) */
            } else if (match(TOKEN_ASYNC)) {
                consume(TOKEN_DEF, "Expected 'def' after 'async'.");
                consume(TOKEN_IDENTIFIER, "Expected method name.");
                Token methodName = parser.previous;
                if (classCompiler.methodCount < 64) {
                    classCompiler.methods[classCompiler.methodCount++] = methodName;
                }
                int constant = identifierConstant(&methodName);
                int methodLine = methodName.line; /* KI-28 (Task 37) */
                function(TYPE_METHOD);
                emitConstOpAtLine(methodLine, OP_METHOD, OP_METHOD_16, constant);
            } else if (match(TOKEN_DEF)) {
                consume(TOKEN_IDENTIFIER, "Expected method name.");
                Token methodName = parser.previous;
                if (classCompiler.methodCount < 64) {
                    classCompiler.methods[classCompiler.methodCount++] = methodName;
                }
                int constant = identifierConstant(&methodName);

                FunctionType type = TYPE_METHOD;
                if (methodName.length == 8 && memcmp(methodName.start, "__init__", 8) == 0) {
                    type = TYPE_INITIALIZER;
                }

                function(type);
                emitConstOpAtLine(methodName.line, OP_METHOD, OP_METHOD_16, constant); /* KI-28 (Task 37) */
            } else if (match(TOKEN_PASS)) {
                while (match(TOKEN_NEWLINE) || match(TOKEN_SEMICOLON));
            } else if (match(TOKEN_STRING)) {
                while (match(TOKEN_NEWLINE) || match(TOKEN_SEMICOLON));
            } else if (check(TOKEN_IDENTIFIER)) {
                advance();
                Token attrName = parser.previous;
                if (match(TOKEN_COLON)) {
                    parseTypeAnnotation();
                }
                if (match(TOKEN_EQUAL)) {
                    namedVariable(className, false);
                    expression();
                    emitConstOp(OP_SET_PROPERTY, OP_SET_PROPERTY_16, identifierConstant(&attrName));
                    emitByte(OP_POP);
                }
                while (match(TOKEN_NEWLINE) || match(TOKEN_SEMICOLON));
            } else {
                error("Only method definitions, docstrings, and class variables are allowed in class body.");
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

void defDeclaration(void) {
    consume(TOKEN_IDENTIFIER, "Expected function name.");
    Token funcName = parser.previous;

    int global = 0;
    bool isLocal = false;
    parseVariable(&funcName, &global, &isLocal);

    if (isLocal) {
        markInitialized();
    }

    function(TYPE_FUNCTION);

    if (!isLocal) {
        emitConstOp(OP_DEFINE_GLOBAL, OP_DEFINE_GLOBAL_16, global);
    }
}

void recordDeclaration(void) {
    consume(TOKEN_IDENTIFIER, "Expected record name.");
    Token recordName = parser.previous;
    int nameConstant = identifierConstant(&recordName);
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
            // Optional type hint on record field: x: int, x: List[str]
            if (match(TOKEN_COLON)) {
                parseTypeAnnotation();
            }
            fieldConstants[fieldCount++] = (uint8_t)identifierConstant(&fieldTok);
        } while (match(TOKEN_COMMA));
    }
    consume(TOKEN_RPAREN, "Expected ')' after record fields.");
    if (match(TOKEN_NEWLINE)) {}

    emitBytes(OP_RECORD_DEF, (uint8_t)nameConstant);
    emitByte((uint8_t)fieldCount);
    for (int i = 0; i < fieldCount; i++) {
        emitByte(fieldConstants[i]);
    }

    if (current->scopeDepth > 0) {
        markInitialized();
    } else {
        emitConstOp(OP_DEFINE_GLOBAL, OP_DEFINE_GLOBAL_16, nameConstant);
    }
}

void enumDeclaration(void) {
    consume(TOKEN_IDENTIFIER, "Expected enum name.");
    Token enumName = parser.previous;
    int nameConstant = identifierConstant(&enumName);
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
            memberConstants[memberCount++] = (uint8_t)identifierConstant(&parser.previous);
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
            memberConstants[memberCount++] = (uint8_t)identifierConstant(&parser.previous);
        } while (match(TOKEN_COMMA));
        if (match(TOKEN_NEWLINE)) {}
    }

    emitBytes(OP_ENUM_DEF, (uint8_t)nameConstant);
    emitByte((uint8_t)memberCount);
    for (int i = 0; i < memberCount; i++) {
        emitByte(memberConstants[i]);
    }

    if (current->scopeDepth > 0) {
        markInitialized();
    } else {
        emitConstOp(OP_DEFINE_GLOBAL, OP_DEFINE_GLOBAL_16, nameConstant);
    }
}

