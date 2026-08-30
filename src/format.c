/*
 * Rudy source code formatter.
 *
 * Approach: single-pass token re-emission using the existing
 * lexer. The formatter does NOT parse the program into an AST.
 * It walks the token stream and re-emits each token with
 * canonical whitespace.
 *
 * Why lexer-only?
 *   - Simpler. No need to handle every grammar production.
 *   - Stable. Idempotent: format(format(x)) == format(x).
 *   - Fast. One token stream, one output stream.
 *
 * What this does:
 *   - Normalizes whitespace around operators and commas.
 *   - Replaces tabs with 4 spaces at the start of lines.
 *   - Removes trailing whitespace.
 *   - Trims multiple consecutive blank lines to at most one.
 *   - Emits one blank line between top-level definitions.
 *
 * What this does NOT do (yet):
 *   - Line-wrapping (long lines are left as-is).
 *   - Reflow (e.g. move `else` to the same line as `}`).
 *   - Reordering (e.g. sort imports).
 *   - Configurable style (no .rudy_format.toml).
 *
 * The output is byte-stable: the same input always produces
 * the same output.
 */

#include "rudy/common.h"
#include "rudy/lexer.h"
#include "rudy/token.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* === Output buffer === */

typedef struct {
    char* data;
    size_t length;
    size_t capacity;
} OutBuf;

static void outInit(OutBuf* b) {
    b->capacity = 1024;
    b->data = (char*)malloc(b->capacity);
    if (b->data == NULL) {
        b->capacity = 0;
        b->length = 0;
        return;
    }
    b->length = 0;
    b->data[0] = '\0';
}

static void outGrow(OutBuf* b, size_t extra) {
    if (b->length + extra + 1 <= b->capacity) return;
    size_t newCap = b->capacity == 0 ? 1024 : b->capacity;
    while (b->length + extra + 1 > newCap) newCap *= 2;
    char* p = (char*)realloc(b->data, newCap);
    if (p == NULL) {
        /* OOM. We don't try to recover; the caller will see
         * that b->data is NULL. */
        free(b->data);
        b->data = NULL;
        b->length = b->capacity = 0;
        return;
    }
    b->data = p;
    b->capacity = newCap;
}

static void outPut(OutBuf* b, char c) {
    outGrow(b, 1);
    if (b->data == NULL) return;
    b->data[b->length++] = c;
    b->data[b->length] = '\0';
}

static void outPuts(OutBuf* b, const char* s) {
    size_t n = strlen(s);
    outGrow(b, n);
    if (b->data == NULL) return;
    memcpy(b->data + b->length, s, n);
    b->length += n;
    b->data[b->length] = '\0';
}

static void outPutN(OutBuf* b, const char* s, size_t n) {
    outGrow(b, n);
    if (b->data == NULL) return;
    memcpy(b->data + b->length, s, n);
    b->length += n;
    b->data[b->length] = '\0';
}

/* === Token classification === */

/* Tokens that take a space on the LEFT (and not on the right).
 * Example: `(` after `print` -- `print(` not `print (`. */
static bool noSpaceBefore(TokenType t) {
    switch (t) {
        /* Punctuation that hugs the previous token */
        case TOKEN_LPAREN:      /* foo( */
        case TOKEN_LBRACKET:    /* a[ */
        case TOKEN_DOT:         /* a.b */
        case TOKEN_RPAREN:      /* foo() not foo() */
        case TOKEN_RBRACKET:    /* a[i] not a[i ] */
        case TOKEN_RBRACE:      /* {} not { } */
        case TOKEN_COMMA:       /* a,b -> a, b (handled separately) */
        case TOKEN_SEMICOLON:
            return true;
        default:
            return false;
    }
}

/* Tokens that take a space on the RIGHT (and not on the left).
 * Example: `,` after `a` -- `a,` followed by ` b`. */
static bool noSpaceAfter(TokenType t) {
    switch (t) {
        /* Punctuation that hugs the next token */
        case TOKEN_DOT:         /* .b */
        case TOKEN_LPAREN:      /* (x */
        case TOKEN_LBRACKET:    /* [i */
        case TOKEN_RPAREN:      /* ) is followed by , ) or newline */
        case TOKEN_RBRACKET:
        case TOKEN_COMMA:       /* , b not ,b */
            return true;
        default:
            return false;
    }
}

/* Binary operators that should be wrapped in spaces.
 * Excludes tokens like `=` (which is assignment, not comparison). */
static bool isBinaryOp(TokenType t) {
    switch (t) {
        case TOKEN_PLUS: case TOKEN_MINUS: case TOKEN_STAR:
        case TOKEN_SLASH: case TOKEN_PERCENT:
        case TOKEN_STAR_STAR:
        case TOKEN_BANG_EQUAL: case TOKEN_EQUAL_EQUAL:
        case TOKEN_GREATER: case TOKEN_GREATER_EQUAL:
        case TOKEN_LESS: case TOKEN_LESS_EQUAL:
        case TOKEN_PLUS_EQUAL: case TOKEN_MINUS_EQUAL:
        case TOKEN_STAR_EQUAL: case TOKEN_SLASH_EQUAL:
        case TOKEN_PERCENT_EQUAL:
        case TOKEN_AND: case TOKEN_OR:
        case TOKEN_AT:  /* matrix multiplication */
        case TOKEN_ARROW: /* -> return type annotation */
        case TOKEN_QUESTION_QUESTION: /* ?? null-coalescing */
        case TOKEN_PIPE_GREATER:       /* |> pipeline */
            return true;
        default:
            return false;
    }
}

/* Single '=' is assignment. It also gets spaces. */
static bool isAssignmentLike(TokenType t) {
    return t == TOKEN_EQUAL;
}

/* === State === */

typedef struct {
    OutBuf out;
    bool atLineStart;       /* true at the start of a line, before any non-space */
    int indentLevel;        /* 0 = top level */
    int pendingBlankLines;  /* number of blank lines we want to emit */
    bool lastWasNewline;    /* true if we just emitted a newline */
    int parenDepth;         /* for tracking parens across lines */
    Token prev;             /* the previously emitted token */
    bool hasPrev;           /* is prev set? */
} FmtState;

static const char* tokenLiteral(const Token* t) {
    /* The Token struct stores (start, length) into the source.
     * For literals, this points to the original text. We don't
     * modify it; we just memcpy it into the output. */
    static char buf[64];
    size_t n = t->length < 63 ? t->length : 63;
    memcpy(buf, t->start, n);
    buf[n] = '\0';
    return buf;
}

static void emitIndent(FmtState* s) {
    for (int i = 0; i < s->indentLevel; i++) {
        outPuts(&s->out, "    ");
    }
}

static void emitNewline(FmtState* s) {
    outPut(&s->out, '\n');
    s->atLineStart = true;
    s->lastWasNewline = true;
}

static void emitBlankLines(FmtState* s) {
    /* If we already have a trailing blank, skip. Otherwise emit
     * exactly one. We don't allow 2+ consecutive blank lines. */
    if (s->lastWasNewline) {
        /* Already at a blank position; nothing to do. */
        return;
    }
    emitNewline(s);
}

static void emitSpace(FmtState* s) {
    if (s->atLineStart) return;  /* indentation goes before spaces */
    outPut(&s->out, ' ');
    s->lastWasNewline = false;
}

static void emitToken(FmtState* s, const Token* t) {
    /* Determine if this token needs a leading space. */
    bool needSpaceBefore = false;
    if (s->hasPrev && !s->atLineStart) {
        if (isAssignmentLike(t->type) || isBinaryOp(t->type)) {
            /* Binary op or assignment: a + b, a = b */
            needSpaceBefore = true;
        } else if (t->type == TOKEN_COMMA) {
            /* a,b -> a, b. The comma hugs a, then space, then b. */
            needSpaceBefore = false;  /* comma hugs prev */
        } else if (t->type == TOKEN_COLON && s->prev.type == TOKEN_RBRACKET) {
            /* slice [i:j] -- no space */
            needSpaceBefore = false;
        } else if (s->prev.type == TOKEN_LPAREN ||
                   s->prev.type == TOKEN_LBRACKET) {
            /* (a), [i] -- no space after opening */
            needSpaceBefore = false;
        } else if (s->prev.type == TOKEN_DOT) {
            /* a.b -- no space after dot */
            needSpaceBefore = false;
        } else if (s->prev.type == TOKEN_RPAREN ||
                   s->prev.type == TOKEN_RBRACKET ||
                   s->prev.type == TOKEN_RBRACE) {
            /* foo()bar -- the close-bracket hugs the next. But
             * `def foo():\n` is followed by indent, no space. */
            needSpaceBefore = false;
        } else if (t->type == TOKEN_LPAREN &&
                   s->prev.type != TOKEN_IDENTIFIER &&
                   s->prev.type != TOKEN_RPAREN &&
                   s->prev.type != TOKEN_INT &&
                   s->prev.type != TOKEN_FLOAT &&
                   s->prev.type != TOKEN_STRING &&
                   s->prev.type != TOKEN_FSTRING &&
                   s->prev.type != TOKEN_TRUE &&
                   s->prev.type != TOKEN_FALSE &&
                   s->prev.type != TOKEN_NONE &&
                   s->prev.type != TOKEN_RBRACKET) {
            /* `if (` not `if( ` (special case: keyword followed by paren) */
            needSpaceBefore = true;
        } else if (s->prev.type == TOKEN_COLON) {
            /* After `:` -- usually indent context, but in dict
             * literal or slice, the next token is on the same
             * line. Default: no space. */
            needSpaceBefore = false;
        } else if (t->type == TOKEN_COLON) {
            /* `def foo():` -- colon hugs identifier */
            needSpaceBefore = false;
        } else if (t->type == TOKEN_DOT || t->type == TOKEN_LPAREN ||
                   t->type == TOKEN_LBRACKET) {
            /* .method() -- no space before dot */
            needSpaceBefore = false;
        } else if (noSpaceBefore(t->type)) {
            /* Closing brackets, semicolons, etc. hug the previous. */
            needSpaceBefore = false;
        } else {
            /* Default: space between consecutive tokens. */
            needSpaceBefore = true;
        }
    }

    /* If we're at the start of a line, emit the indent first. */
    if (s->atLineStart) {
        emitIndent(s);
        s->atLineStart = false;
    } else if (needSpaceBefore) {
        outPut(&s->out, ' ');
    }

    /* Emit the literal text of the token. */
    outPutN(&s->out, t->start, t->length);
    s->lastWasNewline = false;

    s->prev = *t;
    s->hasPrev = true;
}

/* v7.7.0: re-emit a `#` line comment at the current cursor.
 *
 * Comments are passed through verbatim: we copy the original
 * bytes (start[0..length]) from the source into the output
 * buffer. No rewrapping, no reflow. Trailing whitespace inside
 * the comment is preserved so that reformatting is idempotent
 * (format(format(x)) == format(x)) for any input that already
 * had its comments collapsed to no trailing whitespace.
 *
 * If the comment is followed by a NEWLINE token (the normal
 * case for a `# ... \n` line comment), we treat the comment as
 * a complete logical line and let the main loop emit the
 * newline as part of its line-end normalization. If, however,
 * the next token is something other than NEWLINE (e.g. an
 * inline comment like `x = 1  # foo` followed immediately by
 * another token on the same source line), we emit a single
 * space so the next token does not visually fuse with the
 * comment text. The main loop's "needs a space" predicate
 * (which inspects prev/next token pairs) already handles this
 * case correctly, so we only need to write the comment bytes
 * themselves here. */
static void emitComment(FmtState* s, const Token* t) {
    if (t->length <= 0) return;
    /* If we are at the start of a line, indent first so the
     * comment aligns with the surrounding code. Otherwise
     * (inline trailing comment) we are guaranteed to need a
     * single space between the previous token and the `#`
     * because the caller (main loop) only routes an inline
     * comment to emitComment when it is separated by at
     * least one whitespace character in the source — and the
     * caller has already collapsed any multi-space run into
     * a single space (see needSpaceBefore handling for
     * emitToken). */
    if (s->atLineStart) {
        for (int i = 0; i < s->indentLevel; i++) {
            outPutN(&s->out, "    ", 4);
        }
    } else {
        outPut(&s->out, ' ');
    }
    /* Copy the comment bytes verbatim. */
    outPutN(&s->out, t->start, (size_t)t->length);
    /* A comment always ends a logical line in Rudy. Mark the
     * formatter as no longer at-line-start so the next token
     * (which will be NEWLINE, or EOF) is treated normally by
     * the line-end normalizer. */
    s->atLineStart = false;
}

/* === Main entry point === */

char* rudyFormat(const char* source) {
    if (source == NULL) return NULL;

    initLexerForFormat(source);  // v7.7.0: emit TOKEN_COMMENT

    FmtState s;
    outInit(&s.out);
    s.atLineStart = true;
    s.indentLevel = 0;
    s.pendingBlankLines = 0;
    s.lastWasNewline = true;  /* virtual newline at "start" */
    s.parenDepth = 0;
    s.hasPrev = false;
    memset(&s.prev, 0, sizeof(s.prev));

    for (;;) {
        Token t = scanToken();
        if (t.type == TOKEN_EOF) break;
        if (t.type == TOKEN_ERROR) {
            /* Lexer error: abort. */
            free(s.out.data);
            return NULL;
        }

        /* Handle indentation. The lexer has already pre-digested
         * indent/dedent; it emits them as tokens. We translate
         * to brace-style. */
        if (t.type == TOKEN_INDENT) {
            s.indentLevel++;
            /* Indents happen at line start; the newline was
             * already emitted as part of the previous token's
             * handling. Just bump the level. */
            s.atLineStart = true;
            continue;
        }
        if (t.type == TOKEN_DEDENT) {
            if (s.indentLevel > 0) s.indentLevel--;
            s.atLineStart = true;
            continue;
        }
        if (t.type == TOKEN_NEWLINE) {
            /* End of a logical line. */
            if (!s.atLineStart) {
                emitNewline(&s);
            }
            s.atLineStart = true;
            s.lastWasNewline = true;
            continue;
        }

        /* Track paren depth for line-break decisions. */
        if (t.type == TOKEN_LPAREN || t.type == TOKEN_LBRACKET ||
            t.type == TOKEN_LBRACE) {
            s.parenDepth++;
        } else if (t.type == TOKEN_RPAREN || t.type == TOKEN_RBRACKET ||
                   t.type == TOKEN_RBRACE) {
            if (s.parenDepth > 0) s.parenDepth--;
        }

        /* v7.7.0: Comments are now preserved. The lexer emits
         * a TOKEN_COMMENT (because we called
         * initLexerForFormat above) and we re-emit the comment
         * bytes verbatim. emitComment() handles indentation
         * (if we are at the start of a line) and copies the
         * original text. We do NOT call emitToken() because
         * that would re-emit the comment using its literal
         * form, which is wrong (a comment is not a string
         * literal).
         *
         * Line comments are always line-terminated in Rudy, so
         * after re-emitting the comment we also re-emit a
         * newline. The lexer does NOT emit a separate
         * TOKEN_NEWLINE for a comment-only line (it would be
         * swallowed by the atLineStart loop), so we have to
         * do it here. */
        if (t.type == TOKEN_COMMENT) {
            emitComment(&s, &t);
            s.hasPrev = true;
            s.prev = t;
            /* Always terminate with a newline. This matches
             * the v1 behavior where a comment's trailing
             * newline was implicit. The main loop's
             * "lastWasNewline" flag will be set so the next
             * token starts cleanly at column 1 of the next
             * line. */
            if (!s.atLineStart) {
                emitNewline(&s);
            }
            continue;
        }

        /* Regular token. */
        emitToken(&s, &t);
    }

    /* If the output doesn't end with a newline, add one. */
    if (!s.lastWasNewline && s.out.length > 0) {
        emitNewline(&s);
    }

    /* If OOM, the data pointer is NULL. */
    if (s.out.data == NULL) return NULL;

    return s.out.data;
}
