#include "rudy/frontend/compiler_internal.h"

int parseDottedModuleName(void) {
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

static void importStatementImpl(bool lazy) {
    consume(TOKEN_IMPORT, "Expected 'import'.");
    bool hasParen = match(TOKEN_LPAREN);
    do {
        if (hasParen && check(TOKEN_RPAREN)) break;
        int nameConst = parseDottedModuleName();
        int aliasConst = nameConst;
        if (match(TOKEN_AS)) {
            consume(TOKEN_IDENTIFIER, "Expected alias identifier after 'as'.");
            Token aliasName = parser.previous;
            aliasConst = identifierConstant(&aliasName);
        }
        if (nameConst <= UINT8_MAX && aliasConst <= UINT8_MAX) {
            emitBytes(lazy ? OP_LAZY_IMPORT : OP_IMPORT, (uint8_t)nameConst);
            emitByte((uint8_t)aliasConst);
        } else {
            emitByte(lazy ? OP_LAZY_IMPORT_16 : OP_IMPORT_16);
            emitByte((uint8_t)((nameConst >> 8) & 0xff));
            emitByte((uint8_t)(nameConst & 0xff));
            emitByte((uint8_t)((aliasConst >> 8) & 0xff));
            emitByte((uint8_t)(aliasConst & 0xff));
        }
    } while (match(TOKEN_COMMA));
    if (hasParen) {
        consume(TOKEN_RPAREN, "Expected ')' after import list.");
    }

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
    }
}

void importStatement(void) {
    importStatementImpl(false);
}

void lazyImportStatement(void) {
    importStatementImpl(true);
}

void fromStatement(void) {
    consume(TOKEN_FROM, "Expected 'from'.");
    int modConst = parseDottedModuleName();

    consume(TOKEN_IMPORT, "Expected 'import' after module name.");

    if (match(TOKEN_STAR)) {
        ObjString* starStr = copyString("*", 1);
        uint8_t starConst = (uint8_t)makeConstant(OBJ_VAL(starStr));
        emitBytes(OP_IMPORT_FROM, (uint8_t)modConst);
        emitBytes(starConst, starConst);
    } else {
        bool hasParen = match(TOKEN_LPAREN);
        do {
            if (hasParen && check(TOKEN_RPAREN)) break;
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

        if (hasParen) {
            consume(TOKEN_RPAREN, "Expected ')' after import list.");
        }
    }

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
    }
}
