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
 *   - Preserves blank lines (capped at two) and in-bracket line breaks at
 *     their original column.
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
#include "rudy/frontend/lexer.h"
#include "rudy/frontend/token.h"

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
        case TOKEN_ELLIPSIS:    /* ... */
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
        case TOKEN_IS: case TOKEN_IS_NOT:
        case TOKEN_IN: case TOKEN_NOT_IN:
        case TOKEN_AT:  /* matrix multiplication */
        case TOKEN_ARROW: /* -> return type annotation */
        case TOKEN_FAT_ARROW: /* => arrow sugar (Task 42) */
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

#define FMT_MAX_BLANK_LINES 2
#define FMT_DELIM_MAX 64

typedef struct {
    OutBuf out;
    bool atLineStart;       /* true at the start of a line, before any non-space */
    int indentLevel;        /* 0 = top level */
    int pendingBlankLines;  /* blank lines seen but not emitted yet */
    bool lastWasNewline;    /* true if we just emitted a newline */
    int parenDepth;         /* for tracking parens across lines */
    char delimStack[FMT_DELIM_MAX]; /* enclosing ( [ { for colon/dict context */
    int delimTop;
    bool tightNext;         /* previous token was a unary prefix: hug the next */
    bool prevUnary;
    bool continuationNext;  /* next line is a preserved in-bracket continuation */
    int bomLen;             /* UTF-8 BOM bytes already written (0 or 3) */
    Token prev;             /* the previously emitted token */
    bool hasPrev;           /* is prev set? */
} FmtState;

/* Tokens that can end an expression, i.e. after which `(`/`[` is a call or a
 * subscript (hug) rather than a grouping/list literal (space). */
static bool isValueEndingToken(TokenType t) {
    switch (t) {
        case TOKEN_IDENTIFIER:
        case TOKEN_INT:
        case TOKEN_FLOAT:
        case TOKEN_IMAGINARY:
        case TOKEN_STRING:
        case TOKEN_BYTES:
        case TOKEN_FSTRING:
        case TOKEN_TRUE:
        case TOKEN_FALSE:
        case TOKEN_NONE:
        case TOKEN_ELLIPSIS:
        case TOKEN_RPAREN:
        case TOKEN_RBRACKET:
        case TOKEN_RBRACE:
            return true;
        default:
            return false;
    }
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

/* Emit the blank lines collected from the source (capped, and never at the
 * start of the file). Without this the formatter silently glued all top-level
 * definitions together, which made its output look nothing like the repo's
 * canonical files. */
static void flushBlankLines(FmtState* s) {
    while (s->pendingBlankLines > 0 && s->out.length > (size_t)s->bomLen) {
        outPut(&s->out, '\n');
        s->pendingBlankLines--;
    }
    s->pendingBlankLines = 0;
}

static void emitToken(FmtState* s, const Token* t) {
    /* Unary prefixes (`-x`, `+x`, `~x`, `*args`, `**kw`) need different spacing
     * from the binary operators with the same token type. A prefix is unary
     * when the previous token cannot end a value (`return -1`, `x = -1`,
     * `f(*args)`, `a * -b`) or when it is itself a prefix. */
    bool unary = false;
    if (t->type == TOKEN_MINUS || t->type == TOKEN_PLUS || t->type == TOKEN_TILDE ||
        t->type == TOKEN_STAR || t->type == TOKEN_STAR_STAR) {
        if (!s->hasPrev || s->prevUnary) unary = true;
        else unary = !isValueEndingToken(s->prev.type);
    }
    /* `=` inside a call/parameter list is a keyword/default argument and hugs
     * its name: f(text=True), def f(x=1). A statement-level assignment keeps
     * the spaces. */
    bool keywordEquals = (t->type == TOKEN_EQUAL && s->delimTop > 0 &&
                          s->delimStack[s->delimTop - 1] == '(');

    /* Determine if this token needs a leading space. */
    bool needSpaceBefore = false;
    if (s->tightNext) {
        needSpaceBefore = false;
    } else if (s->hasPrev && !s->atLineStart) {
        if (keywordEquals) {
            needSpaceBefore = false;
        } else if (unary) {
            if (s->prev.type == TOKEN_LPAREN || s->prev.type == TOKEN_LBRACKET ||
                s->prev.type == TOKEN_LBRACE) {
                needSpaceBefore = false;   /* f(-1), [ -1 ], f(*args) */
            } else {
                needSpaceBefore = true;    /* return -1, x = -1, a * -b, f(a, -1) */
            }
        } else if (isAssignmentLike(t->type) || isBinaryOp(t->type)) {
            /* Binary op or assignment: a + b, a = b */
            needSpaceBefore = true;
        } else if (t->type == TOKEN_COMMA) {
            /* a,b -> a, b. The comma hugs a, then space, then b. */
            needSpaceBefore = false;  /* comma hugs prev */
        } else if (t->type == TOKEN_COLON && s->prev.type == TOKEN_RBRACKET) {
            /* slice [i:j] -- no space */
            needSpaceBefore = false;
        } else if (s->prev.type == TOKEN_LPAREN ||
                   s->prev.type == TOKEN_LBRACKET ||
                   s->prev.type == TOKEN_LBRACE) {
            /* (a), [i], {"a": 1} -- no space after opening */
            needSpaceBefore = false;
        } else if (s->prev.type == TOKEN_DOT) {
            /* a.b -- no space after dot */
            needSpaceBefore = false;
        } else if (t->type == TOKEN_LPAREN) {
            /* Call/grouping: `f(` hugs a value; `if (` keeps a space. */
            needSpaceBefore = !isValueEndingToken(s->prev.type);
        } else if (t->type == TOKEN_LBRACKET) {
            /* Subscript hugs a value (`a[0]`); a list literal after an
               operator, `=`, `return`, etc. keeps a space. */
            needSpaceBefore = !isValueEndingToken(s->prev.type) &&
                              s->prev.type != TOKEN_DOT;
        } else if (s->prev.type == TOKEN_COLON) {
            /* `{"key": value}` and `x: int` put one space after the colon;
               slices (`a[1:2]`) do not. */
            bool inSlice = s->delimTop > 0 && s->delimStack[s->delimTop - 1] == '[';
            needSpaceBefore = !inSlice;
        } else if (t->type == TOKEN_COLON) {
            /* `def foo():` -- colon hugs identifier */
            needSpaceBefore = false;
        } else if (t->type == TOKEN_DOT) {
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

    /* If we're at the start of a line, emit blank lines + indent first. A
       continuation line keeps its original column so wrapped calls/lists are
       not reflowed into one long line. */
    if (s->atLineStart) {
        flushBlankLines(s);
        if (s->continuationNext) {
            int col = t->column > 1 ? t->column - 1 : 0;
            if (col > 512) col = 512;
            for (int i = 0; i < col; i++) outPut(&s->out, ' ');
            s->continuationNext = false;
        } else {
            emitIndent(s);
        }
        s->atLineStart = false;
    } else if (needSpaceBefore) {
        outPut(&s->out, ' ');
    }

    /* Emit the literal text of the token. */
    outPutN(&s->out, t->start, t->length);
    s->lastWasNewline = false;

    s->prevUnary = unary;
    s->tightNext = unary || keywordEquals;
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
        flushBlankLines(s);
        if (s->continuationNext) {
            int col = t->column > 1 ? t->column - 1 : 0;
            if (col > 512) col = 512;
            for (int i = 0; i < col; i++) outPut(&s->out, ' ');
            s->continuationNext = false;
        } else {
            for (int i = 0; i < s->indentLevel; i++) {
                outPutN(&s->out, "    ", 4);
            }
        }
    } else {
        /* Trailing comment: preserve the author's gap (PEP8 allows >= 2) so
           aligned comments survive formatting; fall back to two spaces when
           the previous token is not on the same source line. */
        int gap = 2;
        if (s->hasPrev && s->prev.line == t->line) {
            int endColumn = s->prev.column + s->prev.length;
            gap = t->column - endColumn;
            if (gap < 1) gap = 1;
            if (gap > 32) gap = 32;
        }
        for (int i = 0; i < gap; i++) outPut(&s->out, ' ');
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

    /* Preserve a UTF-8 BOM: it belongs to the file, not to the tokens. */
    const char* text = source;
    bool hasBom = false;
    if (source[0] && source[1] && source[2] &&
        (unsigned char)source[0] == 0xEF && (unsigned char)source[1] == 0xBB &&
        (unsigned char)source[2] == 0xBF) {
        hasBom = true;
        text += 3;
    }

    initLexerForFormat(text);  // v7.7.0: emit TOKEN_COMMENT

    FmtState s;
    outInit(&s.out);
    s.bomLen = hasBom ? 3 : 0;
    if (hasBom) outPutN(&s.out, "\xEF\xBB\xBF", 3);
    s.atLineStart = true;
    s.indentLevel = 0;
    s.pendingBlankLines = 0;
    s.lastWasNewline = true;  /* virtual newline at "start" */
    s.parenDepth = 0;
    s.delimTop = 0;
    s.tightNext = false;
    s.prevUnary = false;
    s.continuationNext = false;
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
        if (t.type == TOKEN_SOFT_NEWLINE) {
            /* A newline inside brackets/braces: keep it (and the original
               column of the following token) instead of joining lines. */
            if (!s.atLineStart) {
                outPut(&s.out, '\n');
            } else if (s.hasPrev && s.prev.type == TOKEN_COMMENT) {
                /* Comment terminator was already emitted by emitComment. */
                s.prev.type = TOKEN_NEWLINE;
            } else {
                outPut(&s.out, '\n'); /* blank line inside a continuation */
            }
            s.atLineStart = true;
            s.lastWasNewline = true;
            s.continuationNext = true;
            continue;
        }
        if (t.type == TOKEN_NEWLINE) {
            /* End of a logical line. A NEWLINE seen while already at a line
               start is either the terminator of a comment line (already
               re-emitted by the comment handler) or an empty line in the
               source; remember the latter so the next real token can
               reproduce it (capped, never leading). */
            if (!s.atLineStart) {
                emitNewline(&s);
            } else if (s.hasPrev && s.prev.type == TOKEN_COMMENT) {
                /* Comment line: its trailing newline was emitted above. */
                s.prev.type = TOKEN_NEWLINE;
            } else if (s.out.length > (size_t)s.bomLen && s.pendingBlankLines < FMT_MAX_BLANK_LINES) {
                s.pendingBlankLines++;
            }
            s.atLineStart = true;
            s.lastWasNewline = true;
            continue;
        }

        /* Track paren depth and the enclosing-delimiter stack (the latter is
           used to tell a slice colon from a dict/annotation colon and a
           keyword argument `=` from an assignment). Opening delimiters are
           pushed after the token is emitted and closing delimiters are popped
           only after it, so a closing bracket still sees its own context. */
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
        if (t.type == TOKEN_LPAREN || t.type == TOKEN_LBRACKET || t.type == TOKEN_LBRACE) {
            if (s.delimTop < FMT_DELIM_MAX) {
                s.delimStack[s.delimTop++] = (t.type == TOKEN_LPAREN) ? '('
                                            : (t.type == TOKEN_LBRACKET) ? '['
                                                                        : '{';
            }
        } else if (t.type == TOKEN_RPAREN || t.type == TOKEN_RBRACKET || t.type == TOKEN_RBRACE) {
            if (s.delimTop > 0) s.delimTop--;
        }
    }

    /* If the output doesn't end with a newline, add one. */
    if (!s.lastWasNewline && s.out.length > (size_t)s.bomLen) {
        emitNewline(&s);
    }

    /* If OOM, the data pointer is NULL. */
    if (s.out.data == NULL) return NULL;

    return s.out.data;
}
