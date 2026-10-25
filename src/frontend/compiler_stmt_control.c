#include "rudy/frontend/compiler_internal.h"

void raiseStatement(void) {
    if (check(TOKEN_NEWLINE) || check(TOKEN_DEDENT) || check(TOKEN_EOF) || check(TOKEN_SEMICOLON)) {
        emitByte(OP_RERAISE);
    } else {
        expression();
        if (match(TOKEN_FROM)) {
            expression();
            emitByte(OP_RAISE_FROM);
        } else {
            emitByte(OP_RAISE);
        }
    }

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
    }
}

void breakStatement(void) {
    if (current->currentLoop == NULL) {
        error("Can't use 'break' outside of a loop.");
        advance(); /* consume stray token: keep the parser moving (KI-26) */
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
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
    }
}

void continueStatement(void) {
    if (current->currentLoop == NULL) {
        error("Can't use 'continue' outside of a loop.");
        advance(); /* consume stray token: keep the parser moving (KI-26) */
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
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
    }
}

void returnStatement(void) {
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
    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
    }
}

void passStatement(void) {
    consume(TOKEN_PASS, "Expected 'pass'.");
    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
    }
}

void assertStatement(void) {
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

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
    }
}

void delStatement(void) {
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
        emitConstOp(OP_DELETE_PROPERTY, OP_DELETE_PROPERTY_16, prop);
        emitByte(OP_POP);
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

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
    }
}

void globalStatement(void) {
    do {
        consume(TOKEN_IDENTIFIER, "Expected variable name after 'global'.");
        Token varName = parser.previous;
        if (current->explicitGlobalCount < 64) {
            current->explicitGlobals[current->explicitGlobalCount++] = varName;
        }
    } while (match(TOKEN_COMMA));

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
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
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
    }
}

