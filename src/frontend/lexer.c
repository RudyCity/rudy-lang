#include "rudy/frontend/lexer.h"
#include "rudy/frontend/token.h"
#include "rudy/core/utf8.h"
#include "rudy/frontend/unicode_xid_data.h"

Lexer lexer;

const char* tokenTypeToString(TokenType type) {
    switch (type) {
        case TOKEN_LPAREN: return "(";
        case TOKEN_RPAREN: return ")";
        case TOKEN_LBRACKET: return "[";
        case TOKEN_RBRACKET: return "]";
        case TOKEN_LBRACE: return "{";
        case TOKEN_RBRACE: return "}";
        case TOKEN_COMMA: return ",";
        case TOKEN_DOT: return ".";
        case TOKEN_COLON: return ":";
        case TOKEN_SEMICOLON: return ";";
        case TOKEN_PLUS: return "+";
        case TOKEN_MINUS: return "-";
        case TOKEN_STAR: return "*";
        case TOKEN_SLASH: return "/";
        case TOKEN_PERCENT: return "%";
        case TOKEN_STAR_EQUAL: return "*=";
        case TOKEN_SLASH_EQUAL: return "/=";
        case TOKEN_PERCENT_EQUAL: return "%=";
        case TOKEN_STAR_STAR: return "**";
        case TOKEN_SLASH_SLASH: return "//";
        case TOKEN_SLASH_SLASH_EQUAL: return "//=";
        case TOKEN_AMP: return "&";
        case TOKEN_AMP_EQUAL: return "&=";
        case TOKEN_PIPE: return "|";
        case TOKEN_PIPE_EQUAL: return "|=";
        case TOKEN_CARET: return "^";
        case TOKEN_CARET_EQUAL: return "^=";
        case TOKEN_TILDE: return "~";
        case TOKEN_LEFT_SHIFT: return "<<";
        case TOKEN_LEFT_SHIFT_EQUAL: return "<<=";
        case TOKEN_RIGHT_SHIFT: return ">>";
        case TOKEN_RIGHT_SHIFT_EQUAL: return ">>=";
        case TOKEN_WALRUS: return ":=";
        case TOKEN_AT: return "@";
        case TOKEN_EQUAL: return "=";
        case TOKEN_PLUS_EQUAL: return "+=";
        case TOKEN_MINUS_EQUAL: return "-=";
        case TOKEN_EQUAL_EQUAL: return "==";
        case TOKEN_BANG_EQUAL: return "!=";
        case TOKEN_LESS: return "<";
        case TOKEN_LESS_EQUAL: return "<=";
        case TOKEN_GREATER: return ">";
        case TOKEN_GREATER_EQUAL: return ">=";
        case TOKEN_IDENTIFIER: return "identifier";
        case TOKEN_STRING: return "string";
        case TOKEN_BYTES: return "bytes";
        case TOKEN_FSTRING: return "f-string";
        case TOKEN_INT: return "integer";
        case TOKEN_FLOAT: return "float";
        case TOKEN_IMAGINARY: return "imaginary";
        case TOKEN_AND: return "and";
        case TOKEN_AS: return "as";
        case TOKEN_ASSERT: return "assert";
        case TOKEN_ASYNC: return "async";
        case TOKEN_AWAIT: return "await";
        case TOKEN_BREAK: return "break";
        case TOKEN_CASE: return "case";
        case TOKEN_CLASS: return "class";
        case TOKEN_CONTINUE: return "continue";
        case TOKEN_DEF: return "def";
        case TOKEN_DEL: return "del";
        case TOKEN_ELIF: return "elif";
        case TOKEN_ELSE: return "else";
        case TOKEN_ENUM: return "enum";
        case TOKEN_EXCEPT: return "except";
        case TOKEN_FALSE: return "False";
        case TOKEN_FINALLY: return "finally";
        case TOKEN_FOR: return "for";
        case TOKEN_FROM: return "from";
        case TOKEN_GLOBAL: return "global";
        case TOKEN_IF: return "if";
        case TOKEN_IMPORT: return "import";
        case TOKEN_IN: return "in";
        case TOKEN_IS: return "is";
        case TOKEN_IS_NOT: return "is not";
        case TOKEN_MATCH: return "match";
        case TOKEN_NONE: return "None";
        case TOKEN_NONLOCAL: return "nonlocal";
        case TOKEN_NOT: return "not";
        case TOKEN_NOT_IN: return "not in";
        case TOKEN_OR: return "or";
        case TOKEN_PASS: return "pass";
        case TOKEN_RAISE: return "raise";
        case TOKEN_RECORD: return "record";
        case TOKEN_RETURN: return "return";
        case TOKEN_SUPER: return "super";
        case TOKEN_TRUE: return "True";
        case TOKEN_TRY: return "try";
        case TOKEN_WHILE: return "while";
        case TOKEN_YIELD: return "yield";
        case TOKEN_NEWLINE: return "NEWLINE";
        case TOKEN_INDENT: return "INDENT";
        case TOKEN_DEDENT: return "DEDENT";
        case TOKEN_ARROW: return "->";
        case TOKEN_FAT_ARROW: return "=>";
        case TOKEN_QUESTION_DOT: return "?.";
        case TOKEN_QUESTION_QUESTION: return "??";
        case TOKEN_QUESTION_QUESTION_EQUAL: return "?\?=";
        case TOKEN_PIPE_GREATER: return "|>";
        case TOKEN_ELLIPSIS: return "...";
        case TOKEN_ERROR: return "error";
        case TOKEN_EOF: return "EOF";
        case TOKEN_COMMENT: return "COMMENT";
        case TOKEN_SOFT_NEWLINE: return "SOFT_NEWLINE";
        default: return "unknown";
    }
}

void initLexer(const char* source) {
    // Skip UTF-8 BOM if present
    if ((unsigned char)source[0] == 0xEF &&
        (unsigned char)source[1] == 0xBB &&
        (unsigned char)source[2] == 0xBF) {
        source += 3;
    }

    lexer.start = source;
    lexer.current = source;
    lexer.line = 1;
    lexer.column = 1;

    lexer.indentStack[0] = 0;
    lexer.indentCount = 1;
    lexer.pendingDedents = 0;
    lexer.parenDepth = 0;
    lexer.atLineStart = true;
    lexer.hadNewline = false;
    lexer.emitComments = false;  // v7.7.0: default off
    lexer.inBlockComment = false;  // Task 40: no open block comment
    lexer.blockDepth = 0;
}

void initLexerForFormat(const char* source) {
    initLexer(source);
    lexer.emitComments = true;  // v7.7.0: rudy format only
}

static bool isAtEnd(void) {
    return *lexer.current == '\0';
}

static char advance(void) {
    lexer.current++;
    lexer.column++;
    return lexer.current[-1];
}

static char peek(void) {
    return *lexer.current;
}

static char peekNext(void) {
    if (isAtEnd()) return '\0';
    return lexer.current[1];
}

static bool match(char expected) {
    if (isAtEnd()) return false;
    if (*lexer.current != expected) return false;
    lexer.current++;
    lexer.column++;
    return true;
}

static Token makeToken(TokenType type) {
    Token token;
    token.type = type;
    token.start = lexer.start;
    token.length = (int)(lexer.current - lexer.start);
    token.line = lexer.line;
    token.column = lexer.column - token.length;
    return token;
}

static Token errorToken(const char* message) {
    Token token;
    token.type = TOKEN_ERROR;
    token.start = message;
    token.length = (int)strlen(message);
    token.line = lexer.line;
    token.column = lexer.column;
    return token;
}

static bool isAlpha(char c) {
    return (c >= 'a' && c <= 'z') ||
           (c >= 'A' && c <= 'Z') ||
           c == '_';
}

static bool isDigit(char c) {
    return c >= '0' && c <= '9';
}

/* Binary-search the CPython Unicode XID table; prevents symbols, surrogate
 * sequences and invalid UTF-8 bytes from being accepted as identifiers. */
static bool xidInRanges(uint32_t cp, const RudyXidRange* table, int count) {
    int lo = 0, hi = count;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (table[mid].last < cp) lo = mid + 1;
        else hi = mid;
    }
    return lo < count && table[lo].first <= cp;
}

static bool peekUnicodeId(const char* p, bool start, int* width) {
    if ((unsigned char)p[0] < 0x80) return false;
    int avail = 0;
    while (avail < 4 && p[avail] != '\0') ++avail;
    int n = rudyUtf8Span(p, avail);
    if (n < 2) return false;
    const unsigned char* b = (const unsigned char*)p;
    uint32_t cp = (n == 2) ? (((uint32_t)(b[0] & 31) << 6) | (b[1] & 63)) :
                  (n == 3) ? (((uint32_t)(b[0] & 15) << 12) | ((uint32_t)(b[1] & 63) << 6) | (b[2] & 63)) :
                  (((uint32_t)(b[0] & 7) << 18) | ((uint32_t)(b[1] & 63) << 12) | ((uint32_t)(b[2] & 63) << 6) | (b[3] & 63));
    bool good = start
        ? xidInRanges(cp, rudyXidStart, RUDY_XID_START_COUNT)
        : xidInRanges(cp, rudyXidContinue, RUDY_XID_CONTINUE_COUNT);
    if (good) *width = n;
    return good;
}

static TokenType checkKeyword(int start, int length, const char* rest, TokenType type) {
    if (lexer.current - lexer.start == start + length &&
        memcmp(lexer.start + start, rest, length) == 0) {
        return type;
    }
    return TOKEN_IDENTIFIER;
}

static TokenType identifierType(void) {
    switch (lexer.start[0]) {
        case 'a':
            if (lexer.current - lexer.start > 1) {
                if (lexer.start[1] == 'n') return checkKeyword(2, 1, "d", TOKEN_AND);
                if (lexer.start[1] == 's') {
                    if (lexer.current - lexer.start > 2) {
                        if (lexer.start[2] == 'y') return checkKeyword(3, 2, "nc", TOKEN_ASYNC);
                        if (lexer.start[2] == 's') return checkKeyword(3, 3, "ert", TOKEN_ASSERT);
                        break;
                    }
                    return TOKEN_AS;
                }
                if (lexer.start[1] == 'w') return checkKeyword(2, 3, "ait", TOKEN_AWAIT);
            }
            break;
        case 'b': return checkKeyword(1, 4, "reak", TOKEN_BREAK);
        case 'c':
            if (lexer.current - lexer.start > 1) {
                if (lexer.start[1] == 'a') return checkKeyword(2, 2, "se", TOKEN_CASE);
                if (lexer.start[1] == 'l') return checkKeyword(2, 3, "ass", TOKEN_CLASS);
                if (lexer.start[1] == 'o') return checkKeyword(2, 6, "ntinue", TOKEN_CONTINUE);
            }
            break;
        case 'd':
            if (lexer.current - lexer.start > 1 && lexer.start[1] == 'e') {
                if (lexer.current - lexer.start == 3) {
                    if (lexer.start[2] == 'f') return TOKEN_DEF;
                    if (lexer.start[2] == 'l') return TOKEN_DEL;
                }
            }
            break;
        case 'e':
            if (lexer.current - lexer.start > 1) {
                switch (lexer.start[1]) {
                    case 'l':
                        if (lexer.current - lexer.start > 2) {
                            if (lexer.start[2] == 'i') return checkKeyword(3, 1, "f", TOKEN_ELIF);
                            if (lexer.start[2] == 's') return checkKeyword(3, 1, "e", TOKEN_ELSE);
                        }
                        break;
                    case 'n': return checkKeyword(2, 2, "um", TOKEN_ENUM);
                    case 'x': return checkKeyword(2, 4, "cept", TOKEN_EXCEPT);
                }
            }
            break;
        case 'F': return checkKeyword(1, 4, "alse", TOKEN_FALSE);
        case 'f':
            if (lexer.current - lexer.start > 1) {
                if (lexer.start[1] == 'a') return checkKeyword(2, 3, "lse", TOKEN_FALSE);
                if (lexer.start[1] == 'i') return checkKeyword(2, 5, "nally", TOKEN_FINALLY);
                if (lexer.start[1] == 'o') return checkKeyword(2, 1, "r", TOKEN_FOR);
                if (lexer.start[1] == 'r') return checkKeyword(2, 2, "om", TOKEN_FROM);
            }
            break;
        case 'g': return checkKeyword(1, 5, "lobal", TOKEN_GLOBAL);
        case 'i':
            if (lexer.current - lexer.start > 1) {
                switch (lexer.start[1]) {
                    case 'f': return checkKeyword(2, 0, "", TOKEN_IF);
                    case 'm': return checkKeyword(2, 4, "port", TOKEN_IMPORT);
                    case 'n': return checkKeyword(2, 0, "", TOKEN_IN);
                    case 's': return checkKeyword(2, 0, "", TOKEN_IS);
                }
            }
            break;
        case 'l': return checkKeyword(1, 5, "ambda", TOKEN_LAMBDA);
        case 'm': return checkKeyword(1, 4, "atch", TOKEN_MATCH);
        case 'N': return checkKeyword(1, 3, "one", TOKEN_NONE);
        case 'n':
            if (lexer.current - lexer.start > 1) {
                if (lexer.start[1] == 'o') {
                    if (lexer.current - lexer.start > 2 && lexer.start[2] == 'n') {
                        if (lexer.current - lexer.start > 4) {
                            return checkKeyword(2, 6, "nlocal", TOKEN_NONLOCAL);
                        }
                        return checkKeyword(2, 2, "ne", TOKEN_NONE);
                    }
                    return checkKeyword(2, 1, "t", TOKEN_NOT);
                }
            }
            break;
        case 'o': return checkKeyword(1, 1, "r", TOKEN_OR);
        case 'p': return checkKeyword(1, 3, "ass", TOKEN_PASS);
        case 'r':
            if (lexer.current - lexer.start > 1) {
                if (lexer.start[1] == 'a') return checkKeyword(2, 3, "ise", TOKEN_RAISE);
                if (lexer.start[1] == 'e') {
                    if (lexer.current - lexer.start > 2) {
                        if (lexer.start[2] == 'c') return checkKeyword(3, 3, "ord", TOKEN_RECORD);
                        if (lexer.start[2] == 't') return checkKeyword(3, 3, "urn", TOKEN_RETURN);
                    }
                }
            }
            break;
        case 's': return checkKeyword(1, 4, "uper", TOKEN_SUPER);
        case 'T': return checkKeyword(1, 3, "rue", TOKEN_TRUE);
        case 't':
            if (lexer.current - lexer.start > 1) {
                if (lexer.start[1] == 'r') {
                    if (lexer.current - lexer.start > 2 && lexer.start[2] == 'u') return checkKeyword(3, 1, "e", TOKEN_TRUE);
                    if (lexer.current - lexer.start > 2 && lexer.start[2] == 'y') return checkKeyword(3, 0, "", TOKEN_TRY);
                }
            }
            break;
        case 'w':
            if (lexer.current - lexer.start > 1) {
                if (lexer.start[1] == 'h') return checkKeyword(2, 3, "ile", TOKEN_WHILE);
                if (lexer.start[1] == 'i') return checkKeyword(2, 2, "th", TOKEN_WITH);
            }
            break;
        case 'y': return checkKeyword(1, 4, "ield", TOKEN_YIELD);
    }

    return TOKEN_IDENTIFIER;
}

static Token bytesToken(char quote) {
    while (peek() != quote && !isAtEnd()) {
        if (peek() == '\\') {
            advance();
            advance();
        } else if (peek() == '\n') {
            lexer.line++;
            lexer.column = 0;
            advance();
        } else {
            advance();
        }
    }
    if (isAtEnd()) return errorToken("Unterminated bytes literal.");
    advance();
    return makeToken(TOKEN_BYTES);
}

static Token stringToken(char quote, bool isFString) {
    bool isTriple = false;
    if (peek() == quote && peekNext() == quote) {
        isTriple = true;
        advance();
        advance();
    }

    while (!isAtEnd()) {
        if (peek() == quote) {
            if (isTriple) {
                if (peekNext() == quote && lexer.current[1] != '\0' && lexer.current[2] == quote) {
                    advance();
                    advance();
                    advance();
                    return makeToken(isFString ? TOKEN_FSTRING : TOKEN_STRING);
                }
                advance();
            } else {
                advance();
                return makeToken(isFString ? TOKEN_FSTRING : TOKEN_STRING);
            }
        } else if (peek() == '\\' && !isAtEnd()) {
            advance();
            if (!isAtEnd()) advance();
        } else if (peek() == '\n') {
            if (!isTriple) {
                return errorToken("Unterminated string literal on single line.");
            }
            lexer.line++;
            lexer.column = 1;
            advance();
        } else {
            advance();
        }
    }

    return errorToken("Unterminated string literal.");
}

static Token identifier(void) {
    // Check if it's f"..." or f'...'
    if ((lexer.start[0] == 'f' || lexer.start[0] == 'F') && (peek() == '"' || peek() == '\'')) {
        char quote = advance();
        return stringToken(quote, true);
    }

    // Check if it's r"..." or r'...' (raw string)
    if ((lexer.start[0] == 'r' || lexer.start[0] == 'R') && (peek() == '"' || peek() == '\'')) {
        char quote = advance();
        return stringToken(quote, false);
    }

    // Check if it's b"..." or b'...' (bytes literal)
    if ((lexer.start[0] == 'b' || lexer.start[0] == 'B') && (peek() == '"' || peek() == '\'')) {
        char quote = advance();
        return bytesToken(quote);
    }

    // Check if it's rb"..." or br"..." (raw bytes literal)
    if ((lexer.start[0] == 'r' || lexer.start[0] == 'R') && (peek() == 'b' || peek() == 'B') && (peekNext() == '"' || peekNext() == '\'')) {
        advance();
        char quote = advance();
        return stringToken(quote, false);
    }
    if ((lexer.start[0] == 'b' || lexer.start[0] == 'B') && (peek() == 'r' || peek() == 'R') && (peekNext() == '"' || peekNext() == '\'')) {
        advance();
        char quote = advance();
        return stringToken(quote, false);
    }

    for (;;) {
        if (isAlpha(peek()) || isDigit(peek())) { advance(); continue; }
        int width = 0;
        if (!peekUnicodeId(lexer.current, false, &width)) break;
        for (int k = 0; k < width; ++k) advance();
    }
    TokenType type = identifierType();

    // Check for 2-word compound keywords: "is not" and "not in"
    if (type == TOKEN_IS) {
        const char* p = lexer.current;
        int col = lexer.column;
        while (*p == ' ' || *p == '\t') { p++; col++; }
        if (p[0] == 'n' && p[1] == 'o' && p[2] == 't' && !isAlpha(p[3]) && !isDigit(p[3]) && p[3] != '_') {
            lexer.current = p + 3;
            lexer.column = col + 3;
            return makeToken(TOKEN_IS_NOT);
        }
    } else if (type == TOKEN_NOT) {
        const char* p = lexer.current;
        int col = lexer.column;
        while (*p == ' ' || *p == '\t') { p++; col++; }
        if (p[0] == 'i' && p[1] == 'n' && !isAlpha(p[2]) && !isDigit(p[2]) && p[2] != '_') {
            lexer.current = p + 2;
            lexer.column = col + 2;
            return makeToken(TOKEN_NOT_IN);
        }
    }

    return makeToken(type);
}

static Token number(void) {
    TokenType type = TOKEN_INT;

    if (lexer.start[0] == '0' && (peek() == 'x' || peek() == 'X')) {
        advance();
        while (isDigit(peek()) || (peek() >= 'a' && peek() <= 'f') || (peek() >= 'A' && peek() <= 'F') || peek() == '_') {
            advance();
        }
        return makeToken(TOKEN_INT);
    }

    if (lexer.start[0] == '0' && (peek() == 'o' || peek() == 'O')) {
        advance();
        while ((peek() >= '0' && peek() <= '7') || peek() == '_') advance();
        return makeToken(TOKEN_INT);
    }

    if (lexer.start[0] == '0' && (peek() == 'b' || peek() == 'B')) {
        advance();
        while (peek() == '0' || peek() == '1' || peek() == '_') advance();
        return makeToken(TOKEN_INT);
    }

    while (isDigit(peek()) || peek() == '_') advance();

    if (peek() == '.' && isDigit(peekNext())) {
        type = TOKEN_FLOAT;
        advance();
        while (isDigit(peek()) || peek() == '_') advance();
    }

    if (peek() == 'e' || peek() == 'E') {
        type = TOKEN_FLOAT;
        advance();
        if (peek() == '+' || peek() == '-') advance();
        while (isDigit(peek()) || peek() == '_') advance();
    }

    if (peek() == 'j' || peek() == 'J') {
        type = TOKEN_IMAGINARY;
        advance();
    }

    return makeToken(type);
}

// Task 40: scan one line-segment of an open `/* ... */` block comment
// (formatter mode only — the compiler path skips comments wholesale in
// the `case '/'` handler). Entry contract:
//   first == true : lexer.current is just past the opening `/*` and
//                   lexer.start still points at the `/`, so the emitted
//                   segment includes the `/*` opener.
//   first == false: resuming at the start of a continuation line after
//                   the previous segment ended at a newline; leading
//                   whitespace is stripped so the formatter re-indents.
// Emits one TOKEN_COMMENT ending at (not including) the next newline,
// or at the closing `*/` (inclusive) when the comment closes on this
// line. Nesting depth rides in lexer.blockDepth; lexer.inBlockComment
// tells scanToken() whether to resume on the next call.
static Token blockCommentSegment(bool first) {
    if (!first) {
        while (peek() == ' ' || peek() == '\t') advance();
        lexer.start = lexer.current;
    }
    int depth = lexer.blockDepth;
    for (;;) {
        if (isAtEnd()) {
            lexer.inBlockComment = false;
            lexer.blockDepth = 0;
            return errorToken("Unterminated block comment (missing '*/').");
        }
        char ch = advance();
        if (ch == '\n') {
            lexer.line++;
            lexer.column = 1;
            Token t;
            t.type = TOKEN_COMMENT;
            t.start = lexer.start;
            t.length = (int)(lexer.current - lexer.start) - 1;
            t.line = lexer.line - 1;
            t.column = 1;
            lexer.inBlockComment = true;
            lexer.blockDepth = depth;
            return t;
        }
        if (ch == '/' && peek() == '*') {
            advance();
            depth++;
        } else if (ch == '*' && peek() == '/') {
            advance();
            depth--;
            if (depth == 0) {
                lexer.inBlockComment = false;
                lexer.blockDepth = 0;
                Token t;
                t.type = TOKEN_COMMENT;
                t.start = lexer.start;
                t.length = (int)(lexer.current - lexer.start);
                t.line = lexer.line;
                t.column = lexer.column - t.length;
                return t;
            }
        }
    }
}

Token scanToken(void) {
    // Task 40: continue an open block comment (formatter mode). This
    // must run before the pendingDedents/atLineStart machinery so the
    // interior lines of a multi-line block comment never emit
    // INDENT/DEDENT or NEWLINE tokens.
    if (lexer.inBlockComment) {
        return blockCommentSegment(false);
    }
    if (lexer.pendingDedents > 0) {
        lexer.pendingDedents--;
        Token token;
        token.type = TOKEN_DEDENT;
        token.start = lexer.current;
        token.length = 0;
        token.line = lexer.line;
        token.column = lexer.column;
        return token;
    }

    while (lexer.atLineStart) {
        int indentCol = 0;
        const char* p = lexer.current;

        while (*p == ' ' || *p == '\t') {
            if (*p == ' ') indentCol += 1;
            else if (*p == '\t') indentCol += 4 - (indentCol % 4);
            p++;
        }

        if (*p == '\r' || *p == '\n' || *p == '#') {
            lexer.current = p;
            if (*p != '#' && lexer.emitComments) {
                /* Formatter mode: a blank line is preserved as an empty
                   NEWLINE token so `rudy format` can reproduce the author's
                   paragraph breaks instead of gluing everything together.
                   (The normal lexer swallows blank lines while skipping
                   indentation.) Consume the line break and stay at line start
                   so the next call continues with the following line. */
                if (*lexer.current == '\r') lexer.current++;
                if (*lexer.current == '\n') lexer.current++;
                Token blankTok;
                blankTok.type = TOKEN_NEWLINE;
                blankTok.start = p;
                blankTok.length = 0;
                blankTok.line = lexer.line;
                blankTok.column = 1;
                lexer.line++;
                lexer.column = 1;
                return blankTok;
            }
            if (*lexer.current == '#') {
                // v7.7.0: optionally emit a TOKEN_COMMENT instead of skipping.
                if (lexer.emitComments) {
                    /* We are about to emit a single token for
                     * the line (either INDENT, DEDENT, or
                     * COMMENT). Mark `atLineStart = false` so
                     * the next call to scanToken() does NOT
                     * re-enter this `while (atLineStart)` block
                     * — otherwise it would see the same `#`
                     * byte and re-emit a DEDENT (because
                     * `indentCol` would be 0 on the second
                     * pass, smaller than the level we just
                     * pushed). */
                    lexer.atLineStart = false;
                    /* For a comment-only line we still want
                     * the formatter to see the right indent
                     * level. Compute the indent column and,
                     * if it differs from the current stack
                     * top, emit an INDENT or DEDENT token
                     * first. This mirrors the code-path for
                     * non-comment lines below (line ~435+).
                     *
                     * Note: `indentCol` was already computed
                     * in the surrounding `while (lexer.atLineStart)`
                     * loop. We re-use it here. */
                    int currentIndent = lexer.indentStack[lexer.indentCount - 1];
                    if (indentCol > currentIndent) {
                        if (lexer.indentCount >= MAX_INDENT_LEVELS) {
                            return errorToken("Too many indentation levels.");
                        }
                        lexer.indentStack[lexer.indentCount++] = indentCol;
                        Token tok;
                        tok.type = TOKEN_INDENT;
                        tok.start = lexer.current;
                        tok.length = 0;
                        tok.line = lexer.line;
                        tok.column = lexer.column;
                        return tok;
                    } else if (indentCol < currentIndent) {
                        int targetIdx = -1;
                        for (int i = lexer.indentCount - 1; i >= 0; i--) {
                            if (lexer.indentStack[i] == indentCol) {
                                targetIdx = i;
                                break;
                            }
                        }
                        if (targetIdx == -1) {
                            return errorToken("IndentationError: unindent does not match any outer indentation level.");
                        }
                        int dedentCount = (lexer.indentCount - 1) - targetIdx;
                        lexer.indentCount = targetIdx + 1;
                        lexer.pendingDedents = dedentCount - 1;
                        Token tok;
                        tok.type = TOKEN_DEDENT;
                        tok.start = lexer.current;
                        tok.length = 0;
                        tok.line = lexer.line;
                        tok.column = lexer.column;
                        return tok;
                    }
                    /* indentCol == currentIndent: no indent
                     * change needed; fall through and emit
                     * the COMMENT token below. */
                    const char* commentStart = p;
                    while (*lexer.current != '\n' && *lexer.current != '\0') {
                        lexer.current++;
                    }
                    Token t;
                    t.type = TOKEN_COMMENT;
                    t.start = commentStart;
                    t.length = (int)(lexer.current - commentStart);
                    t.line = lexer.line;
                    t.column = lexer.column;
                    return t;
                }
                while (*lexer.current != '\n' && *lexer.current != '\0') {
                    lexer.current++;
                }
            }
            if (*lexer.current == '\r') lexer.current++;
            if (*lexer.current == '\n') {
                lexer.current++;
                lexer.line++;
                lexer.column = 1;
            }
            continue;
        }

        if (*p == '\0') {
            lexer.current = p;
            if (lexer.indentCount > 1) {
                lexer.pendingDedents = lexer.indentCount - 1;
                lexer.indentCount = 1;
                return scanToken();
            }
            lexer.atLineStart = false;
            break;
        }

        lexer.current = p;
        lexer.column = indentCol + 1;
        lexer.atLineStart = false;

        int currentIndent = lexer.indentStack[lexer.indentCount - 1];

        if (indentCol > currentIndent) {
            if (lexer.indentCount >= MAX_INDENT_LEVELS) {
                return errorToken("Too many indentation levels.");
            }
            lexer.indentStack[lexer.indentCount++] = indentCol;
            Token token;
            token.type = TOKEN_INDENT;
            token.start = lexer.current;
            token.length = 0;
            token.line = lexer.line;
            token.column = lexer.column;
            return token;
        } else if (indentCol < currentIndent) {
            int targetIdx = -1;
            for (int i = lexer.indentCount - 1; i >= 0; i--) {
                if (lexer.indentStack[i] == indentCol) {
                    targetIdx = i;
                    break;
                }
            }

            if (targetIdx == -1) {
                return errorToken("IndentationError: unindent does not match any outer indentation level.");
            }

            int dedentCount = (lexer.indentCount - 1) - targetIdx;
            lexer.indentCount = targetIdx + 1;
            lexer.pendingDedents = dedentCount - 1;

            Token token;
            token.type = TOKEN_DEDENT;
            token.start = lexer.current;
            token.length = 0;
            token.line = lexer.line;
            token.column = lexer.column;
            return token;
        }
    }

    for (;;) {
        lexer.start = lexer.current;

        if (isAtEnd()) {
            if (lexer.indentCount > 1) {
                lexer.pendingDedents = lexer.indentCount - 1;
                lexer.indentCount = 1;
                return scanToken();
            }
            return makeToken(TOKEN_EOF);
        }

        char c = advance();

        switch (c) {
            case ' ':
            case '\t':
                break;

            case '\\':
                if (peek() == '\r') advance();
                if (peek() == '\n') {
                    advance();
                    lexer.line++;
                    lexer.column = 1;
                } else {
                    return errorToken("Unexpected character after line continuation backslash.");
                }
                break;

            case '#':
                // v7.7.0: optionally emit a TOKEN_COMMENT instead of skipping.
                if (lexer.emitComments) {
                    /* advance() already consumed the `#`, so
                     * `lexer.current` points one past it. The
                     * comment range is [lexer.current, end-of-line).
                     * We rewind `t.start` by 1 to include the
                     * `#` itself. */
                    Token t;
                    t.type = TOKEN_COMMENT;
                    t.start = lexer.current - 1;  // points at the `#`
                    /* advance until we see the newline (or EOF) */
                    while (peek() != '\n' && !isAtEnd()) advance();
                    t.length = (int)(lexer.current - t.start);
                    t.line = lexer.line;
                    t.column = lexer.column - t.length;
                    return t;
                }
                while (peek() != '\n' && !isAtEnd()) advance();
                break;

            case '\r':
                if (peek() == '\n') advance();
                /* fallthrough */
            case '\n': {
                int nlLine = lexer.line;
                lexer.line++;
                lexer.column = 1;
                if (lexer.parenDepth > 0) {
                    if (lexer.emitComments) {
                        /* Formatter mode preserves line breaks inside
                           brackets/braces, so the formatter can reproduce
                           the author's wrapping instead of joining
                           continuation lines. */
                        Token soft = makeToken(TOKEN_SOFT_NEWLINE);
                        soft.line = nlLine;
                        return soft;
                    }
                    break;
                }
                lexer.atLineStart = true;
                Token nlTok = makeToken(TOKEN_NEWLINE);
                nlTok.line = nlLine;
                return nlTok;
           }

            case '(':
                lexer.parenDepth++;
                return makeToken(TOKEN_LPAREN);
            case ')':
                if (lexer.parenDepth > 0) lexer.parenDepth--;
                return makeToken(TOKEN_RPAREN);
            case '[':
                lexer.parenDepth++;
                return makeToken(TOKEN_LBRACKET);
            case ']':
                if (lexer.parenDepth > 0) lexer.parenDepth--;
                return makeToken(TOKEN_RBRACKET);
            case '{':
                lexer.parenDepth++;
                return makeToken(TOKEN_LBRACE);
            case '}':
                if (lexer.parenDepth > 0) lexer.parenDepth--;
                return makeToken(TOKEN_RBRACE);

            case ',': return makeToken(TOKEN_COMMA);
            case '.':
                if (peek() == '.' && peekNext() == '.') {
                    advance();
                    advance();
                    return makeToken(TOKEN_ELLIPSIS);
                }
                return makeToken(TOKEN_DOT);
            case ':':
                if (match('=')) return makeToken(TOKEN_WALRUS);
                return makeToken(TOKEN_COLON);
            case ';': return makeToken(TOKEN_SEMICOLON);
            case '@': return makeToken(TOKEN_AT);

            case '+':
                return makeToken(match('=') ? TOKEN_PLUS_EQUAL : TOKEN_PLUS);
            case '-':
                if (match('>')) return makeToken(TOKEN_ARROW);
                return makeToken(match('=') ? TOKEN_MINUS_EQUAL : TOKEN_MINUS);
            case '*':
                if (match('*')) return makeToken(TOKEN_STAR_STAR);
                return makeToken(match('=') ? TOKEN_STAR_EQUAL : TOKEN_STAR);
            case '/':
                // Task 40: C-style block comment `/* ... */`. Nesting is
                // allowed (Rust/Swift style): `/* /* */ */` is one comment.
                // A `/*` inside a string literal is untouched (stringToken
                // owns it); a `/*` after `#` is just comment text because
                // the `#` path already consumed to end of line.
                if (peek() == '*') {
                    advance();  // consume '*'; lexer.start still points at '/'
                    if (lexer.emitComments) {
                        // Formatter mode: emit the first line segment of
                        // the comment; later lines resume via the
                        // inBlockComment hook at the top of scanToken().
                        lexer.blockDepth = 1;
                        return blockCommentSegment(true);
                    }
                    // Compiler path: skip the whole comment silently,
                    // counting nested openers, tracking lines.
                    int depth = 1;
                    for (;;) {
                        if (isAtEnd()) {
                            return errorToken("Unterminated block comment (missing '*/').");
                        }
                        char ch = advance();
                        if (ch == '\n') {
                            lexer.line++;
                            lexer.column = 1;
                        } else if (ch == '/' && peek() == '*') {
                            advance();
                            depth++;
                        } else if (ch == '*' && peek() == '/') {
                            advance();
                            depth--;
                            if (depth == 0) break;
                        }
                    }
                    break;
                }
                if (match('/')) {
                    return makeToken(match('=') ? TOKEN_SLASH_SLASH_EQUAL : TOKEN_SLASH_SLASH);
                }
                return makeToken(match('=') ? TOKEN_SLASH_EQUAL : TOKEN_SLASH);
            case '%':
                return makeToken(match('=') ? TOKEN_PERCENT_EQUAL : TOKEN_PERCENT);

            case '&':
                return makeToken(match('=') ? TOKEN_AMP_EQUAL : TOKEN_AMP);
            case '^':
                return makeToken(match('=') ? TOKEN_CARET_EQUAL : TOKEN_CARET);
            case '~':
                return makeToken(TOKEN_TILDE);

            case '=':
                // Task 42: `=>` arrow sugar wins over `==`/`=`; the
                // `>=` path (case '>') is untouched.
                if (match('>')) return makeToken(TOKEN_FAT_ARROW);
                return makeToken(match('=') ? TOKEN_EQUAL_EQUAL : TOKEN_EQUAL);
            case '!':
                if (match('=')) return makeToken(TOKEN_BANG_EQUAL);
                return errorToken("Expected '!=' after '!'.");
            case '<':
                if (match('<')) return makeToken(match('=') ? TOKEN_LEFT_SHIFT_EQUAL : TOKEN_LEFT_SHIFT);
                return makeToken(match('=') ? TOKEN_LESS_EQUAL : TOKEN_LESS);
            case '>':
                if (match('>')) return makeToken(match('=') ? TOKEN_RIGHT_SHIFT_EQUAL : TOKEN_RIGHT_SHIFT);
                return makeToken(match('=') ? TOKEN_GREATER_EQUAL : TOKEN_GREATER);

            case '?':
                if (match('?')) return makeToken(match('=') ?
                        TOKEN_QUESTION_QUESTION_EQUAL : TOKEN_QUESTION_QUESTION);
                if (match('.')) return makeToken(TOKEN_QUESTION_DOT);
                return errorToken("Unexpected '?' (expected '?\\?' or '?.').");

            case '|':
                if (match('>')) return makeToken(TOKEN_PIPE_GREATER);
                if (match('=')) return makeToken(TOKEN_PIPE_EQUAL);
                return makeToken(TOKEN_PIPE);

            case '"':
            case '\'':
                return stringToken(c, false);

            default:
                if (isDigit(c)) return number();
                if (isAlpha(c)) return identifier();
                if ((unsigned char)c >= 0x80) {
                    int width = 0;
                    if (peekUnicodeId(lexer.start, true, &width)) {
                        /* scanToken already advanced exactly one byte. */
                        for (int k = 1; k < width; ++k) advance();
                        return identifier();
                    }
                }
                return errorToken("Unexpected character.");
        }
    }
}

/* Task 42: lookahead probe for paren-form arrow sugar `(a, b) => expr`.
 * Re-scans the source starting at `parenStart` (the '(' character) using a
 * throwaway copy of the lexer state: accepts ONLY `(a, b)`-shaped
 * bare-identifier parameter lists followed by '=>' (empty list `()` is
 * allowed; trailing comma rejected; no defaults/annotations in v1). Any
 * other token shape returns false so the caller falls back to normal
 * grouping/tuple parsing. The live lexer state is restored byte-exactly
 * before returning and parser state is never touched. */
bool lexerProbeArrowParams(const char* parenStart) {
    if (parenStart == NULL || parenStart[0] != '(') return false;
    Lexer saved = lexer;
    initLexer(parenStart);
    bool ok = false;
    Token t = scanToken();
    if (t.type == TOKEN_LPAREN) {
        t = scanToken();
        bool danglingComma = false;
        while (t.type == TOKEN_IDENTIFIER) {
            danglingComma = false;
            t = scanToken();
            if (t.type == TOKEN_COMMA) { danglingComma = true; t = scanToken(); }
        }
        if (t.type == TOKEN_RPAREN && !danglingComma) {
            t = scanToken();
            ok = (t.type == TOKEN_FAT_ARROW);
        }
    }
    lexer = saved;
    return ok;
}
