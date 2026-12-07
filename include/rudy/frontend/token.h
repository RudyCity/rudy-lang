#ifndef RUDY_TOKEN_H
#define RUDY_TOKEN_H

#include "rudy/common.h"

typedef enum {
    // Single-character tokens
    TOKEN_LPAREN, TOKEN_RPAREN,
    TOKEN_LBRACKET, TOKEN_RBRACKET,
    TOKEN_LBRACE, TOKEN_RBRACE,
    TOKEN_COMMA, TOKEN_DOT, TOKEN_COLON, TOKEN_SEMICOLON,
    TOKEN_PLUS, TOKEN_MINUS, TOKEN_STAR, TOKEN_SLASH, TOKEN_PERCENT,
    TOKEN_AT, // @ (matrix multiplication / decorator)

    // One or two character tokens
    TOKEN_BANG_EQUAL, TOKEN_EQUAL, TOKEN_EQUAL_EQUAL,
    TOKEN_GREATER, TOKEN_GREATER_EQUAL,
    TOKEN_LESS, TOKEN_LESS_EQUAL,
    TOKEN_PLUS_EQUAL, TOKEN_MINUS_EQUAL,
    TOKEN_STAR_EQUAL, TOKEN_SLASH_EQUAL, TOKEN_PERCENT_EQUAL,
    TOKEN_STAR_STAR, // Power **
    TOKEN_SLASH_SLASH, TOKEN_SLASH_SLASH_EQUAL, // // //=
    TOKEN_AMP, TOKEN_AMP_EQUAL, // & &=
    TOKEN_PIPE, TOKEN_PIPE_EQUAL, // | |=
    TOKEN_CARET, TOKEN_CARET_EQUAL, // ^ ^=
    TOKEN_TILDE, // ~
    TOKEN_LEFT_SHIFT, TOKEN_LEFT_SHIFT_EQUAL, // << <<=
    TOKEN_RIGHT_SHIFT, TOKEN_RIGHT_SHIFT_EQUAL, // >> >>=
    TOKEN_WALRUS, // :=

    // Literals
    TOKEN_IDENTIFIER, TOKEN_STRING, TOKEN_BYTES, TOKEN_FSTRING, TOKEN_INT, TOKEN_FLOAT, TOKEN_IMAGINARY,

    // Keywords
    TOKEN_AND, TOKEN_AS, TOKEN_ASSERT, TOKEN_ASYNC, TOKEN_AWAIT, TOKEN_BREAK, TOKEN_CASE, TOKEN_CLASS, TOKEN_CONTINUE, TOKEN_DEF,
    TOKEN_DEL, TOKEN_ELIF, TOKEN_ELSE, TOKEN_ENUM, TOKEN_EXCEPT, TOKEN_FALSE, TOKEN_FINALLY,
    TOKEN_FOR, TOKEN_FROM, TOKEN_GLOBAL, TOKEN_IF, TOKEN_IMPORT, TOKEN_IN,
    TOKEN_IS, TOKEN_IS_NOT, TOKEN_LAMBDA, TOKEN_MATCH, TOKEN_NONE, TOKEN_NONLOCAL, TOKEN_NOT, TOKEN_NOT_IN, TOKEN_OR, TOKEN_PASS,
    TOKEN_RAISE, TOKEN_RECORD, TOKEN_RETURN, TOKEN_SUPER, TOKEN_TRUE, TOKEN_TRY, TOKEN_WHILE,
    TOKEN_WITH, TOKEN_YIELD,

    // Indentation and formatting tokens
    TOKEN_NEWLINE,
    TOKEN_INDENT,
    TOKEN_DEDENT,

    // Special operators & tokens
    TOKEN_ARROW,              // ->
    TOKEN_FAT_ARROW,          // => (Task 42: arrow sugar, lowered to lambda)
    TOKEN_QUESTION_DOT,       // ?.
    TOKEN_QUESTION_QUESTION,  // ??
    TOKEN_QUESTION_QUESTION_EQUAL, // ?\?= (nullish assignment)
    TOKEN_PIPE_GREATER,       // |>
    TOKEN_ELLIPSIS,           // ...
    TOKEN_ERROR,
    TOKEN_EOF,
    TOKEN_COMMENT,  // `# ... \n` (v7.7.0; emitted only when lexer.emitComments is true)
    TOKEN_SOFT_NEWLINE // newline inside () [] {} (emitted only in formatter mode)
} TokenType;

typedef struct {
    TokenType type;
    const char* start;
    int length;
    int line;
    int column;
} Token;

const char* tokenTypeToString(TokenType type);

#endif // RUDY_TOKEN_H
