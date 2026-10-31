#include "rudy/frontend/compiler_internal.h"
#include "rudy/web/jsx_parser.h"

static void ellipsisLiteral(bool canAssign) {
    (void)canAssign;
    emitConstant(OBJ_VAL(copyString("...", 3)));
}

ParseRule rules[] = {
    [TOKEN_LPAREN]        = {grouping, call,   PREC_CALL},
    [TOKEN_RPAREN]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_LBRACKET]      = {listLiteral, subscript, PREC_CALL},
    [TOKEN_RBRACKET]      = {NULL,     NULL,   PREC_NONE},
    [TOKEN_LBRACE]        = {dictOrSetLiteral, NULL, PREC_NONE},
    [TOKEN_RBRACE]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_COMMA]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_DOT]           = {NULL,     dot,    PREC_CALL},
    [TOKEN_COLON]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_SEMICOLON]     = {NULL,     NULL,   PREC_NONE},
    [TOKEN_PLUS]          = {unary,    binary, PREC_TERM},
    [TOKEN_MINUS]         = {unary,    binary, PREC_TERM},
    [TOKEN_STAR]          = {NULL,     binary, PREC_FACTOR},
    [TOKEN_SLASH]         = {NULL,     binary, PREC_FACTOR},
    [TOKEN_SLASH_SLASH]   = {NULL,     binary, PREC_FACTOR},
    [TOKEN_SLASH_SLASH_EQUAL] = {NULL, NULL,   PREC_NONE},
    [TOKEN_PERCENT]       = {NULL,     binary, PREC_FACTOR},
    [TOKEN_STAR_STAR]     = {NULL,     binary, PREC_POWER},
    [TOKEN_AMP]           = {NULL,     binary, PREC_BIT_AND},
    [TOKEN_AMP_EQUAL]     = {NULL,     NULL,   PREC_NONE},
    [TOKEN_PIPE]          = {NULL,     binary, PREC_BIT_OR},
    [TOKEN_PIPE_EQUAL]    = {NULL,     NULL,   PREC_NONE},
    [TOKEN_CARET]         = {NULL,     binary, PREC_BIT_XOR},
    [TOKEN_CARET_EQUAL]   = {NULL,     NULL,   PREC_NONE},
    [TOKEN_TILDE]         = {unary,    NULL,   PREC_NONE},
    [TOKEN_LEFT_SHIFT]    = {NULL,     binary, PREC_SHIFT},
    [TOKEN_LEFT_SHIFT_EQUAL] = {NULL,  NULL,   PREC_NONE},
    [TOKEN_RIGHT_SHIFT]   = {NULL,     binary, PREC_SHIFT},
    [TOKEN_RIGHT_SHIFT_EQUAL] = {NULL, NULL,   PREC_NONE},
    [TOKEN_WALRUS]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_AT]            = {NULL,     binary, PREC_FACTOR},
    [TOKEN_BANG_EQUAL]    = {NULL,     comparison, PREC_COMPARISON},
    [TOKEN_EQUAL]         = {NULL,     NULL,       PREC_NONE},
    [TOKEN_EQUAL_EQUAL]   = {NULL,     comparison, PREC_COMPARISON},
    [TOKEN_GREATER]       = {NULL,     comparison, PREC_COMPARISON},
    [TOKEN_GREATER_EQUAL] = {NULL,       comparison, PREC_COMPARISON},
    [TOKEN_LESS]          = {jsxLiteral, comparison, PREC_COMPARISON},
    [TOKEN_LESS_EQUAL]    = {NULL,       comparison, PREC_COMPARISON},
    [TOKEN_PLUS_EQUAL]    = {NULL,     NULL,   PREC_NONE},
    [TOKEN_MINUS_EQUAL]   = {NULL,     NULL,   PREC_NONE},
    [TOKEN_STAR_EQUAL]    = {NULL,     NULL,   PREC_NONE},
    [TOKEN_SLASH_EQUAL]   = {NULL,     NULL,   PREC_NONE},
    [TOKEN_PERCENT_EQUAL] = {NULL,     NULL,   PREC_NONE},
    [TOKEN_IDENTIFIER]    = {variable, NULL,   PREC_NONE},
    [TOKEN_STRING]        = {string,   NULL,   PREC_NONE},
    [TOKEN_BYTES]         = {bytesLiteral, NULL, PREC_NONE},
    [TOKEN_FSTRING]       = {fstring,  NULL,   PREC_NONE},
    [TOKEN_INT]           = {number,   NULL,   PREC_NONE},
    [TOKEN_FLOAT]         = {number,   NULL,   PREC_NONE},
    [TOKEN_IMAGINARY]     = {imaginary, NULL, PREC_NONE},
    [TOKEN_AND]           = {NULL,     and_,   PREC_AND},
    [TOKEN_AS]            = {NULL,     NULL,   PREC_NONE},
    [TOKEN_ASSERT]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_ASYNC]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_AWAIT]         = {awaitExpression, NULL, PREC_NONE},
    [TOKEN_BREAK]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_CASE]          = {NULL,     NULL,   PREC_NONE},
    [TOKEN_CLASS]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_CONTINUE]      = {NULL,     NULL,   PREC_NONE},
    [TOKEN_DEF]           = {NULL,     NULL,   PREC_NONE},
    [TOKEN_DEL]           = {NULL,     NULL,   PREC_NONE},
    [TOKEN_ELIF]          = {NULL,     NULL,   PREC_NONE},
    [TOKEN_ELSE]          = {NULL,     NULL,   PREC_NONE},
    [TOKEN_ENUM]          = {NULL,     NULL,   PREC_NONE},
    [TOKEN_EXCEPT]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_FALSE]         = {literal,  NULL,   PREC_NONE},
    [TOKEN_FINALLY]       = {NULL,     NULL,   PREC_NONE},
    [TOKEN_FOR]           = {NULL,     NULL,   PREC_NONE},
    [TOKEN_FROM]          = {NULL,     NULL,   PREC_NONE},
    [TOKEN_GLOBAL]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_IF]            = {NULL,     conditional, PREC_CONDITIONAL},
    [TOKEN_IMPORT]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_IN]            = {NULL,     comparison, PREC_COMPARISON},
    [TOKEN_IS]            = {NULL,     comparison, PREC_COMPARISON},
    [TOKEN_IS_NOT]        = {NULL,     comparison, PREC_COMPARISON},
    [TOKEN_LAMBDA]        = {lambdaExpression, NULL, PREC_NONE},
    [TOKEN_MATCH]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_NONE]          = {literal,  NULL,   PREC_NONE},
    [TOKEN_NONLOCAL]      = {NULL,     NULL,   PREC_NONE},
    [TOKEN_NOT]           = {unary,    NULL,   PREC_NONE},
    [TOKEN_NOT_IN]        = {NULL,     comparison, PREC_COMPARISON},
    [TOKEN_OR]            = {NULL,     or_,    PREC_OR},
    [TOKEN_PASS]          = {NULL,     NULL,   PREC_NONE},
    [TOKEN_RAISE]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_RECORD]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_RETURN]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_SUPER]         = {super_,   NULL,   PREC_NONE},
    [TOKEN_TRUE]          = {literal,  NULL,   PREC_NONE},
    [TOKEN_TRY]           = {NULL,     NULL,   PREC_NONE},
    [TOKEN_WHILE]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_WITH]          = {NULL,     NULL,   PREC_NONE},
    [TOKEN_YIELD]         = {yieldExpression, NULL, PREC_NONE},
    [TOKEN_NEWLINE]       = {NULL,     NULL,   PREC_NONE},
    [TOKEN_INDENT]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_DEDENT]        = {NULL,     NULL,   PREC_NONE},
    [TOKEN_ARROW]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_QUESTION_DOT]  = {NULL,     safeDot, PREC_CALL},
    [TOKEN_QUESTION_QUESTION] = {NULL, nullCoalesce, PREC_OR},
    [TOKEN_QUESTION_QUESTION_EQUAL] = {NULL, NULL, PREC_NONE},
    [TOKEN_PIPE_GREATER]  = {NULL,     pipeOp, PREC_ASSIGNMENT},
    [TOKEN_ELLIPSIS]      = {ellipsisLiteral, NULL, PREC_NONE},
    [TOKEN_ERROR]         = {NULL,     NULL,   PREC_NONE},
    [TOKEN_EOF]           = {NULL,     NULL,   PREC_NONE},
    [TOKEN_COMMENT]       = {NULL,     NULL,   PREC_NONE},
};

ParseRule* getRule(TokenType type) {
    return &rules[type];
}

void parsePrecedence(Precedence precedence) {
    int savedExprStart = current->exprStartChunkOffset;
    current->exprStartChunkOffset = currentChunk()->count;

    advance();
    ParseFn prefixRule = getRule(parser.previous.type)->prefix;
    if (prefixRule == NULL) {
        error("Expected expression.");
        current->exprStartChunkOffset = savedExprStart;
        return;
    }

    bool canAssign = precedence <= PREC_ASSIGNMENT;
    prefixRule(canAssign);

    while (precedence <= getRule(parser.current.type)->precedence) {
        advance();
        ParseFn infixRule = getRule(parser.previous.type)->infix;
        if (infixRule == NULL) {
            error("Expected expression.");
            current->exprStartChunkOffset = savedExprStart;
            return;
        }
        infixRule(canAssign);
    }

    if (canAssign && (match(TOKEN_EQUAL) || match(TOKEN_PLUS_EQUAL) || match(TOKEN_MINUS_EQUAL))) {
        error("Invalid assignment target.");
    }

    current->exprStartChunkOffset = savedExprStart;
}

void expression(void) {
    parsePrecedence(PREC_ASSIGNMENT);
}
