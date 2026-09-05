// =============================================================================
// jsx_parser.c — Native JSX / HTML Literal Parser for Rudy Pratt Compiler
// =============================================================================
// Enables first-class JSX syntax (<tag prop="val">{child}</tag>) in Rudy code.
// Emits bytecode that builds the Virtual DOM element dictionary directly.
// =============================================================================

#include "rudy/jsx_parser.h"
#include "rudy/compiler_internal.h"
#include "rudy/memory.h"
#include "rudy/object.h"

static bool isJsxIdentifierOrKeyword(TokenType t) {
    return (t == TOKEN_IDENTIFIER) || (t >= TOKEN_AND && t <= TOKEN_YIELD);
}

void jsxLiteral(bool canAssign) {
    (void)canAssign;
    // When jsxLiteral is called, parser.previous is TOKEN_LESS ('<')

    if (!isJsxIdentifierOrKeyword(parser.current.type)) {
        consume(TOKEN_IDENTIFIER, "Expected tag or component name after '<' in JSX element.");
        return;
    }
    advance();
    Token tagTok = parser.previous;

    // 1. $$typeof: "Symbol(react.element)"
    emitConstant(OBJ_VAL(copyString("$$typeof", 8)));
    emitConstant(OBJ_VAL(copyString("Symbol(react.element)", 21)));

    // 2. type: "tag"
    emitConstant(OBJ_VAL(copyString("type", 4)));
    emitConstant(OBJ_VAL(copyString(tagTok.start, tagTok.length)));

    // 3. props: {...}
    emitConstant(OBJ_VAL(copyString("props", 5)));

    int propCount = 0;
    while (!check(TOKEN_GREATER) && !check(TOKEN_SLASH) && !check(TOKEN_EOF)) {
        if (parser.panicMode) break;

        if (!isJsxIdentifierOrKeyword(parser.current.type)) {
            errorAtCurrent("Expected attribute name in JSX element.");
            advance();
            break;
        }
        advance();
        Token attrTok = parser.previous;

        emitConstant(OBJ_VAL(copyString(attrTok.start, attrTok.length)));

        if (match(TOKEN_EQUAL)) {
            if (match(TOKEN_LBRACE)) {
                expression();
                consume(TOKEN_RBRACE, "Expected '}' after JSX attribute expression.");
            } else if (match(TOKEN_STRING)) {
                int len = parser.previous.length - 2;
                if (len < 0) len = 0;
                emitConstant(OBJ_VAL(copyString(parser.previous.start + 1, len)));
            } else if (match(TOKEN_INT) || match(TOKEN_FLOAT)) {
                double val = strtod(parser.previous.start, NULL);
                emitConstant(FLOAT_VAL(val));
            } else {
                expression();
            }
        } else {
            emitByte(OP_TRUE);
        }
        propCount++;
    }
    emitBytes(OP_BUILD_DICT, (uint8_t)propCount);

    // 4. children: [...]
    emitConstant(OBJ_VAL(copyString("children", 8)));

    if (match(TOKEN_SLASH)) {
        consume(TOKEN_GREATER, "Expected '>' after '/' in self-closing JSX element.");
        emitBytes(OP_BUILD_LIST, 0);
    } else {
        consume(TOKEN_GREATER, "Expected '>' after JSX opening tag.");

        int childCount = 0;
        while (!check(TOKEN_EOF)) {
            if (parser.panicMode) break;

            if (check(TOKEN_LESS)) {
                Lexer savedLex = lexer;
                Token savedCurr = parser.current;
                Token savedPrev = parser.previous;
                Token nextTok = scanToken();
                bool isClosing = (nextTok.type == TOKEN_SLASH);
                lexer = savedLex;
                parser.current = savedCurr;
                parser.previous = savedPrev;

                if (isClosing) {
                    advance(); // '<'
                    advance(); // '/'
                    if (isJsxIdentifierOrKeyword(parser.current.type)) {
                        advance();
                    } else {
                        consume(TOKEN_IDENTIFIER, "Expected closing tag name in JSX.");
                    }
                    consume(TOKEN_GREATER, "Expected '>' after JSX closing tag.");
                    break;
                } else {
                    advance(); // '<'
                    jsxLiteral(false);
                    childCount++;
                }
            } else if (match(TOKEN_LBRACE)) {
                expression();
                consume(TOKEN_RBRACE, "Expected '}' after JSX child expression.");
                childCount++;
            } else if (match(TOKEN_STRING)) {
                int len = parser.previous.length - 2;
                if (len < 0) len = 0;
                emitConstant(OBJ_VAL(copyString(parser.previous.start + 1, len)));
                childCount++;
            } else if (match(TOKEN_INT) || match(TOKEN_FLOAT)) {
                double val = strtod(parser.previous.start, NULL);
                emitConstant(FLOAT_VAL(val));
                childCount++;
            } else if (isJsxIdentifierOrKeyword(parser.current.type)) {
                advance();
                emitConstant(OBJ_VAL(copyString(parser.previous.start, parser.previous.length)));
                childCount++;
            } else {
                advance();
            }
        }
        emitBytes(OP_BUILD_LIST, (uint8_t)childCount);
    }

    // Build complete VNode dictionary with 4 entries
    emitBytes(OP_BUILD_DICT, 4);
}
