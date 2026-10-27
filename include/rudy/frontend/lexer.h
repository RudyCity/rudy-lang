#ifndef RUDY_LEXER_H
#define RUDY_LEXER_H

#include "rudy/common.h"
#include "rudy/frontend/token.h"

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
    int parenDepth;
    bool atLineStart;
    bool hadNewline;

    // v7.7.0: when true, `# ... \n` line comments are emitted
    // as TOKEN_COMMENT instead of being silently skipped. The
    // default is false (compiler/VM behavior unchanged).
    bool emitComments;

    // Task 40: C-style block comments `/* ... */`. While inBlockComment
    // is true, scanToken() is resuming an open block comment in
    // formatter mode and emits one TOKEN_COMMENT per line segment
    // until the matching `*/` closes (nesting allowed via blockDepth).
    // The compiler path never sets these (comments are skipped whole).
    bool inBlockComment;
    int blockDepth;
} Lexer;

extern Lexer lexer;

void initLexer(const char* source);
// v7.7.0: identical to initLexer but turns on comment emission.
// Used only by `rudy format`; the compiler and VM still use
// initLexer() and see no behavioral change.
void initLexerForFormat(const char* source);
// Task 42: lookahead probe for paren-form arrow sugar `(a, b) => expr`.
// Re-scans from `parenStart` (the '(' character) with a throwaway copy
// of the lexer state; accepts only bare-identifier parameter lists
// followed by '=>'. Restores the live lexer state before returning.
bool lexerProbeArrowParams(const char* parenStart);
Token scanToken(void);

#endif // RUDY_LEXER_H
