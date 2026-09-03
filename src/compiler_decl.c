#include "rudy/compiler_internal.h"

void block(void) {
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

#define MAX_PRESCAN_LOCALS 64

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

    Token stmtLhsTokens[64];
    int stmtLhsCount = 0;

    Token prev2 = {0};
    Token prev = parser.previous;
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
            if (stmtLhsCount < 64) {
                stmtLhsTokens[stmtLhsCount++] = curr;
            }
        }

        prev2 = prev;
        prev = curr;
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
        emitByte(OP_NONE);
        declareVariable(&candidateNames[i]);
        markInitialized();
    }
}

void function(FunctionType type) {
    Compiler compiler;
    initCompiler(&compiler, type);
    beginScope();

    consume(TOKEN_LPAREN, "Expected '(' after function name.");
    if (!check(TOKEN_RPAREN)) {
        bool isFirst = true;
        do {
            bool isVarargs = false;
            bool isKwargs = false;
            if (match(TOKEN_STAR_STAR)) {
                isKwargs = true;
                current->function->hasKwargs = true;
            } else if (match(TOKEN_STAR)) {
                isVarargs = true;
                current->function->hasVarargs = true;
            }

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

            // Optional default value: = 10, = "abc", = True, = None
            if (!isVarargs && !isKwargs && match(TOKEN_EQUAL)) {
                Value defaultVal = NONE_VAL;
                bool isNeg = false;
                if (match(TOKEN_MINUS)) isNeg = true;
                if (match(TOKEN_INT)) {
                    char buf[128]; int len = parser.previous.length; if (len >= 127) len = 127; int j = 0;
                    for (int i = 0; i < len; i++) { if (parser.previous.start[i] != '_') buf[j++] = parser.previous.start[i]; }
                    buf[j] = '\0';
                    int64_t val = (buf[0] == '0' && (buf[1] == 'o' || buf[1] == 'O')) ? (int64_t)strtoll(buf + 2, NULL, 8) : (int64_t)strtoll(buf, NULL, 0);
                    if (isNeg) val = -val;
                    defaultVal = INT_VAL(val);
                } else if (match(TOKEN_FLOAT)) {
                    char buf[128]; int len = parser.previous.length; if (len >= 127) len = 127; int j = 0;
                    for (int i = 0; i < len; i++) { if (parser.previous.start[i] != '_') buf[j++] = parser.previous.start[i]; }
                    buf[j] = '\0';
                    double val = strtod(buf, NULL);
                    if (isNeg) val = -val;
                    defaultVal = FLOAT_VAL(val);
                } else if (match(TOKEN_STRING)) {
                    const char* s = parser.previous.start + 1;
                    int len = parser.previous.length - 2;
                    defaultVal = OBJ_VAL(copyString(s, len));
                } else if (match(TOKEN_TRUE)) {
                    defaultVal = BOOL_VAL(true);
                } else if (match(TOKEN_FALSE)) {
                    defaultVal = BOOL_VAL(false);
                } else if (match(TOKEN_NONE)) {
                    defaultVal = NONE_VAL;
                } else {
                    errorAtCurrent("Only literals supported as default parameter values.");
                }
                if (current->function->defaultCount < 16) {
                    current->function->defaults[current->function->defaultCount++] = defaultVal;
                }
            }

            if (current->function->paramNameCount < 16) {
                current->function->paramNames[current->function->paramNameCount++] =
                    copyString(paramName.start, paramName.length);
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

    preScanFunctionLocals();

    block();

    ObjFunction* function = endCompiler();
    emitConstOp(OP_CLOSURE, OP_CLOSURE_16, makeConstant(OBJ_VAL(function)));

    for (int i = 0; i < function->upvalueCount; i++) {
        emitByte(compiler.upvalues[i].isLocal ? 1 : 0);
        emitByte(compiler.upvalues[i].index);
    }
}

void method(void) {
    consume(TOKEN_IDENTIFIER, "Expected method name.");
    int constant = identifierConstant(&parser.previous);

    FunctionType type = TYPE_METHOD;
    if (parser.previous.length == 8 && memcmp(parser.previous.start, "__init__", 8) == 0) {
        type = TYPE_INITIALIZER;
    }

    function(type);
    emitConstOp(OP_METHOD, OP_METHOD_16, constant);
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
            if (match(TOKEN_ASYNC)) {
                consume(TOKEN_DEF, "Expected 'def' after 'async'.");
                method();
            } else if (match(TOKEN_DEF)) {
                method();
            } else if (match(TOKEN_PASS)) {
                while (match(TOKEN_NEWLINE) || match(TOKEN_SEMICOLON));
            } else if (match(TOKEN_STRING)) {
                while (match(TOKEN_NEWLINE) || match(TOKEN_SEMICOLON));
            } else if (check(TOKEN_IDENTIFIER)) {
                advance();
                Token attrName = parser.previous;
                if (match(TOKEN_COLON)) {
                    consume(TOKEN_IDENTIFIER, "Expected type after ':'.");
                    if (match(TOKEN_LBRACKET)) {
                        while (!check(TOKEN_RBRACKET) && !check(TOKEN_EOF)) advance();
                        consume(TOKEN_RBRACKET, "Expected ']' after generic type.");
                    }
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

