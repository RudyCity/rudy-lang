#ifndef RUDY_LEXER_H
#define RUDY_LEXER_H

#include "rudy/common.h"
#include "rudy/token.h"

#define MAX_INDENT_LEVELS 128

typedef struct {
    const char* start;
    const char* current;
    int line;
    int column;

    // Indentation tracking
    int indentStack[MAX_INDENT_LEVELS];
    int indentCount;
    int pendingDedents;
    int parenDepth; // Inside (), [], {} newlines are ignored
    bool atLineStart;
    bool hadNewline;
} Lexer;

void initLexer(const char* source);
Token scanToken(void);

#endif // RUDY_LEXER_H
