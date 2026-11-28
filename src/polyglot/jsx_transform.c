// =============================================================================
// jsx_transform.c — JSX -> __rudy_jsx(...) transpiler for the CLI
// =============================================================================
// Used when `rudy file.jsx` (or `rudy js file.jsx`) runs a file: markup is
// rewritten to helper calls and a small runtime is prepended, so the result is
// plain JavaScript that the embedded QuickJS engine can evaluate.
//
// Deliberately not a full TypeScript compiler: type annotations are left as-is
// and will be rejected by QuickJS (documented in docs/polyglot.md).
// =============================================================================

#include "rudy/polyglot/jsx_transform.h"
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char* data;
    size_t len;
    size_t cap;
} OutBuf;

static bool outInit(OutBuf* b, size_t cap) {
    b->data = (char*)malloc(cap);
    if (!b->data) return false;
    b->cap = cap;
    b->len = 0;
    b->data[0] = '\0';
    return true;
}

static bool outEnsure(OutBuf* b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return true;
    size_t cap = b->cap * 2 + extra + 128;
    char* next = (char*)realloc(b->data, cap);
    if (!next) return false;
    b->data = next;
    b->cap = cap;
    return true;
}

static bool outAppendN(OutBuf* b, const char* s, size_t n) {
    if (!outEnsure(b, n)) return false;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

static bool outAppend(OutBuf* b, const char* s) { return outAppendN(b, s, strlen(s)); }

static bool outChar(OutBuf* b, char c) { return outAppendN(b, &c, 1); }

static bool outPrintf(OutBuf* b, const char* fmt, ...) {
    char tmp[512];
    va_list args, copy;
    va_start(args, fmt);
    va_copy(copy, args);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, args);
    va_end(args);
    if (n < 0) { va_end(copy); return false; }
    if ((size_t)n < sizeof(tmp)) { va_end(copy); return outAppendN(b, tmp, (size_t)n); }
    char* big = (char*)malloc((size_t)n + 1);
    if (!big) { va_end(copy); return false; }
    vsnprintf(big, (size_t)n + 1, fmt, copy);
    va_end(copy);
    bool ok = outAppendN(b, big, (size_t)n);
    free(big);
    return ok;
}

static bool isIdentStart(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$';
}

static bool isIdentChar(char c) {
    return isIdentStart(c) || (c >= '0' && c <= '9') || c == '-' || c == '.' || c == ':';
}

static const char* kPrelude =
    "function __rudy_jsx(tag, props) {\n"
    "  var children = Array.prototype.slice.call(arguments, 2);\n"
    "  if (typeof tag === 'string' && typeof globalThis[tag] === 'function') {\n"
    "    var p = Object.assign({}, props || {});\n"
    "    if (children.length > 0) p.children = children.length === 1 ? children[0] : children;\n"
    "    return globalThis[tag](p);\n"
    "  }\n"
    "  return { tag: tag, props: props || {}, children: children };\n"
    "}\n";

typedef struct {
    const char* src;
    size_t len;
    size_t i;
    char* err;
    size_t errLen;
    bool failed;
} Jsx;

static void jsxError(Jsx* t, const char* fmt, ...) {
    if (t->failed) return;
    t->failed = true;
    if (!t->err || t->errLen == 0) return;
    va_list args;
    va_start(args, fmt);
    vsnprintf(t->err, t->errLen, fmt, args);
    va_end(args);
}

static void skipSpace(Jsx* t) {
    while (t->i < t->len && (t->src[t->i] == ' ' || t->src[t->i] == '\t' ||
                             t->src[t->i] == '\r' || t->src[t->i] == '\n')) {
        t->i++;
    }
}

/* Copy a balanced {...} expression body (without the braces). */
static bool copyBraceExpression(Jsx* t, OutBuf* out) {
    if (t->i >= t->len || t->src[t->i] != '{') return false;
    size_t start = ++t->i;
    size_t end = start;
    int depth = 1;
    while (end < t->len) {
        char c = t->src[end];
        if (c == '\'' || c == '"' || c == '`') {
            char quote = c;
            end++;
            while (end < t->len && t->src[end] != quote) {
                if (t->src[end] == '\\' && end + 1 < t->len) end++;
                end++;
            }
            if (end < t->len) end++;
            continue;
        }
        if (c == '{') depth++;
        else if (c == '}') {
            depth--;
            if (depth == 0) break;
        }
        end++;
    }
    if (end >= t->len) {
        jsxError(t, "unterminated JSX expression at offset %zu", start - 1);
        return false;
    }
    if (!outAppendN(out, t->src + start, end - start)) return false;
    t->i = end + 1;
    return true;
}

/* Emit a JS string literal for a JSX text child. */
static bool emitText(Jsx* t, OutBuf* out, size_t start, size_t stop) {
    if (stop <= start) return true;
    /* Collapse whitespace runs that contain a newline (JSX trims them). */
    size_t s = start, e = stop;
    bool multiline = false;
    for (size_t k = start; k < stop; k++) if (t->src[k] == '\n') { multiline = true; break; }
    if (multiline) {
        while (s < e && (t->src[s] == ' ' || t->src[s] == '\t' || t->src[s] == '\r' || t->src[s] == '\n')) s++;
        while (e > s && (t->src[e - 1] == ' ' || t->src[e - 1] == '\t' || t->src[e - 1] == '\r' || t->src[e - 1] == '\n')) e--;
    }
    if (e <= s) return true;
    if (!outAppend(out, ", \"")) return false;
    for (size_t k = s; k < e; k++) {
        char c = t->src[k];
        if (c == '"' || c == '\\') { if (!outChar(out, '\\')) return false; if (!outChar(out, c)) return false; }
        else if (c == '\n') { if (!outAppend(out, "\\n")) return false; }
        else if (c == '\r') { if (!outAppend(out, "\\r")) return false; }
        else if (c == '\t') { if (!outAppend(out, "\\t")) return false; }
        else { if (!outChar(out, c)) return false; }
    }
    return outChar(out, '"');
}

static bool parseElement(Jsx* t, OutBuf* out);

/* Parse the contents of an element after its '>' up to the matching close. */
static bool parseChildren(Jsx* t, OutBuf* out, const char* closeName) {
    (void)closeName;
    while (t->i < t->len) {
        char c = t->src[t->i];
        if (c == '<') {
            size_t save = t->i;
            t->i++;
            if (t->i < t->len && t->src[t->i] == '/') {
                /* Closing tag: </name> or </> */
                t->i++;
                if (t->i < t->len && t->src[t->i] == '>') { t->i++; return true; }
                while (t->i < t->len && t->src[t->i] != '>') t->i++;
                if (t->i < t->len) t->i++;
                return true;
            }
            t->i = save;
            if (!outAppend(out, ", ")) return false; /* element as a child argument */
            if (!parseElement(t, out)) return false;
            continue;
        }
        if (c == '{') {
            if (!outAppend(out, ", ")) return false;
            if (!copyBraceExpression(t, out)) return false;
            continue;
        }
        size_t start = t->i;
        while (t->i < t->len && t->src[t->i] != '<' && t->src[t->i] != '{') t->i++;
        if (!emitText(t, out, start, t->i)) return false;
    }
    jsxError(t, "unterminated JSX element");
    return false;
}

static bool parseName(Jsx* t, char* buf, size_t cap) {
    size_t n = 0;
    if (t->i >= t->len || !isIdentStart(t->src[t->i])) return false;
    while (t->i < t->len && isIdentChar(t->src[t->i])) {
        if (n + 1 >= cap) break;
        buf[n++] = t->src[t->i++];
    }
    buf[n] = '\0';
    return true;
}

static bool parseElement(Jsx* t, OutBuf* out) {
    if (t->i >= t->len || t->src[t->i] != '<') {
        jsxError(t, "expected '<' at offset %zu", t->i);
        return false;
    }
    t->i++;
    skipSpace(t);

    bool fragment = false;
    char tag[128] = {0};
    if (t->i < t->len && t->src[t->i] == '>') {
        fragment = true;
        t->i++; /* <> */
    } else {
        if (!parseName(t, tag, sizeof(tag))) {
            jsxError(t, "expected a tag name at offset %zu", t->i);
            return false;
        }
    }

    /* Attributes */
    OutBuf props;
    if (!outInit(&props, 256)) { jsxError(t, "out of memory"); return false; }
    int propCount = 0;

    while (!t->failed && t->i < t->len) {
        skipSpace(t);
        if (t->i >= t->len) break;
        if (t->src[t->i] == '/' && t->i + 1 < t->len && t->src[t->i + 1] == '>') {
            t->i += 2;
            break;
        }
        if (t->src[t->i] == '>') { t->i++; break; }
        if (t->src[t->i] == '{') {
            /* Spread attribute {...expr} */
            if (propCount > 0) outAppend(&props, ", ");
            if (!outAppend(&props, "...")) { jsxError(t, "out of memory"); break; }
            if (!copyBraceExpression(t, &props)) break;
            propCount++;
            continue;
        }
        char name[128];
        size_t n = 0;
        while (t->i < t->len && (isIdentChar(t->src[t->i]) || t->src[t->i] == '-')) {
            if (n + 1 < sizeof(name)) name[n++] = t->src[t->i];
            t->i++;
        }
        name[n] = '\0';
        if (n == 0) {
            jsxError(t, "expected an attribute name at offset %zu", t->i);
            break;
        }
        skipSpace(t);
        if (propCount > 0) outAppend(&props, ", ");
        outPrintf(&props, "\"%s\": ", name);
        if (t->i < t->len && t->src[t->i] == '=') {
            t->i++;
            skipSpace(t);
            if (t->i < t->len && (t->src[t->i] == '"' || t->src[t->i] == '\'')) {
                char quote = t->src[t->i++];
                size_t start = t->i;
                while (t->i < t->len && t->src[t->i] != quote) t->i++;
                if (t->i >= t->len) { jsxError(t, "unterminated attribute string"); break; }
                outChar(&props, '"');
                for (size_t k = start; k < t->i; k++) {
                    char c = t->src[k];
                    if (c == '"' || c == '\\') outChar(&props, '\\');
                    outChar(&props, c);
                }
                outChar(&props, '"');
                t->i++;
            } else if (t->i < t->len && t->src[t->i] == '{') {
                if (!copyBraceExpression(t, &props)) break;
            } else {
                size_t start = t->i;
                while (t->i < t->len && !strchr(" \t\r\n/>", t->src[t->i])) t->i++;
                outAppendN(&props, t->src + start, t->i - start);
            }
        } else {
            outAppend(&props, "true");
        }
        propCount++;
    }

    if (t->failed) { free(props.data); return false; }

    bool selfClosing = false;
    {
        /* The loop above consumed either "/>" or ">". Detect self-closing by
         * looking back one character. */
        if (t->i >= 2 && t->src[t->i - 1] == '>' && t->src[t->i - 2] == '/') selfClosing = true;
    }

    if (fragment) {
        outAppend(out, "__rudy_jsx(null, {");
        outAppendN(out, props.data ? props.data : "", props.len);
        outAppend(out, "}");
    } else {
        outPrintf(out, "__rudy_jsx(\"%s\", {", tag);
        outAppendN(out, props.data ? props.data : "", props.len);
        outAppend(out, "}");
    }
    free(props.data);

    if (selfClosing) {
        outAppend(out, ")");
        return !t->failed;
    }

    if (!parseChildren(t, out, tag)) {
        outAppend(out, ")"); /* keep the output balanced while bailing out */
        return false;
    }

    outAppend(out, ")");
    return !t->failed;
}

static bool isStatementKeywordBefore(const char* src, size_t pos, size_t start) {
    size_t end = pos;
    while (end > start && (src[end - 1] == ' ' || src[end - 1] == '\t' || src[end - 1] == '\n' || src[end - 1] == '\r')) end--;
    size_t begin = end;
    while (begin > start && isIdentStart(src[begin - 1])) begin--;
    size_t n = end - begin;
    static const char* kws[] = { "return", "case", "default", "yield", "await", "typeof", NULL };
    for (int i = 0; kws[i]; i++) {
        size_t k = strlen(kws[i]);
        if (n == k && strncmp(src + begin, kws[i], k) == 0) return true;
    }
    return false;
}

char* jsxTransformSource(const char* source, char* err, size_t errLen) {
    if (err && errLen) err[0] = '\0';
    if (!source) {
        if (err && errLen) snprintf(err, errLen, "empty source");
        return NULL;
    }
    size_t len = strlen(source);
    Jsx t;
    memset(&t, 0, sizeof(t));
    t.src = source;
    t.len = len;
    t.err = err;
    t.errLen = errLen;

    OutBuf out;
    if (!outInit(&out, len + 512)) {
        if (err && errLen) snprintf(err, errLen, "out of memory");
        return NULL;
    }
    if (!outAppend(&out, kPrelude)) { free(out.data); return NULL; }

    size_t segmentStart = 0;
    char lastSig = '\0';
    while (t.i < t.len && !t.failed) {
        char c = t.src[t.i];
        if (c == '\'' || c == '"' || c == '`') {
            char quote = c;
            size_t start = t.i;
            t.i++;
            while (t.i < t.len && t.src[t.i] != quote) {
                if (t.src[t.i] == '\\' && t.i + 1 < t.len) t.i++;
                t.i++;
            }
            if (t.i < t.len) t.i++;
            /* Flush the pending plain-text segment before the literal. */
            outAppendN(&out, t.src + segmentStart, start - segmentStart);
            outAppendN(&out, t.src + start, t.i - start);
            segmentStart = t.i;
            lastSig = quote;
            continue;
        }
        if (c == '/' && t.i + 1 < t.len && (t.src[t.i + 1] == '/' || t.src[t.i + 1] == '*')) {
            size_t start = t.i;
            if (t.src[t.i + 1] == '/') {
                while (t.i < t.len && t.src[t.i] != '\n') t.i++;
            } else {
                t.i += 2;
                while (t.i + 1 < t.len && !(t.src[t.i] == '*' && t.src[t.i + 1] == '/')) t.i++;
                t.i = (t.i + 1 < t.len) ? t.i + 2 : t.len;
            }
            outAppendN(&out, t.src + segmentStart, start - segmentStart);
            outAppendN(&out, t.src + start, t.i - start);
            segmentStart = t.i;
            continue;
        }
        if (c == '<' && t.i + 1 < t.len &&
            (isIdentStart(t.src[t.i + 1]) || t.src[t.i + 1] == '>')) {
            bool exprContext = (lastSig == '\0' || strchr("(,=:[?&|!+-*%^~;{}", lastSig) != NULL);
            if (!exprContext && isStatementKeywordBefore(t.src, t.i, segmentStart)) exprContext = true;
            if (exprContext) {
                size_t start = t.i;
                outAppendN(&out, t.src + segmentStart, start - segmentStart);
                if (!parseElement(&t, &out)) break;
                segmentStart = t.i;
                lastSig = ')';
                continue;
            }
        }
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') lastSig = c;
        t.i++;
    }

    if (!t.failed) outAppendN(&out, t.src + segmentStart, len - segmentStart);
    if (t.failed) {
        free(out.data);
        return NULL;
    }
    return out.data;
}
