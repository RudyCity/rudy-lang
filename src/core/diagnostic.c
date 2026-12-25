#include "rudy/core/diagnostic.h"
#include "rudy/runtime/vm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

static DiagnosticFormat currentFormat = DIAG_FORMAT_RICH;
static bool formatInitialized = false;
static char currentFileBuf[1024] = "<script>";
static const char* currentSourcePtr = NULL;

void diagnosticInit(void) {
    if (formatInitialized) return;
    formatInitialized = true;

    const char* envFmt = getenv("RUDY_ERROR_FORMAT");
    if (envFmt != NULL) {
        diagnosticSetFormatByName(envFmt);
    } else {
        const char* envAi = getenv("RUDY_AI_ERRORS");
        if (envAi != NULL && (strcmp(envAi, "1") == 0 || strcmp(envAi, "true") == 0)) {
            currentFormat = DIAG_FORMAT_AI;
        } else {
            currentFormat = DIAG_FORMAT_RICH;
        }
    }
}

void diagnosticSetFormat(DiagnosticFormat format) {
    currentFormat = format;
    formatInitialized = true;
}

DiagnosticFormat diagnosticGetFormat(void) {
    diagnosticInit();
    return currentFormat;
}

bool diagnosticSetFormatByName(const char* name) {
    if (name == NULL) return false;
    if (strcmp(name, "rich") == 0) {
        currentFormat = DIAG_FORMAT_RICH;
    } else if (strcmp(name, "ai") == 0) {
        currentFormat = DIAG_FORMAT_AI;
    } else if (strcmp(name, "json") == 0) {
        currentFormat = DIAG_FORMAT_JSON;
    } else if (strcmp(name, "plain") == 0) {
        currentFormat = DIAG_FORMAT_PLAIN;
    } else {
        return false;
    }
    formatInitialized = true;
    return true;
}

void diagnosticSetCurrentFile(const char* file) {
    if (file != NULL && file[0] != '\0') {
        strncpy(currentFileBuf, file, sizeof(currentFileBuf) - 1);
        currentFileBuf[sizeof(currentFileBuf) - 1] = '\0';
    } else {
        strcpy(currentFileBuf, "<script>");
    }
}

const char* diagnosticGetCurrentFile(void) {
    return currentFileBuf;
}

void diagnosticSetCurrentSource(const char* source) {
    currentSourcePtr = source;
}

const char* diagnosticGetCurrentSource(void) {
    return currentSourcePtr;
}

DiagnosticCategory diagnosticClassify(const char* rawMsg) {
    if (rawMsg == NULL) return DIAG_CAT_RUNTIME;
    if (strstr(rawMsg, "UnboundLocalError")) return DIAG_CAT_UNBOUND_LOCAL;
    if (strstr(rawMsg, "IndentationError") ||
        strstr(rawMsg, "Expected indented block") ||
        strstr(rawMsg, "Unexpected indent") ||
        strstr(rawMsg, "Unexpected dedent") ||
        strstr(rawMsg, "Expected unindent")) {
        return DIAG_CAT_INDENTATION;
    }
    if (strstr(rawMsg, "SyntaxError") || strstr(rawMsg, "Expected ") ||
        strstr(rawMsg, "Unexpected ") || strstr(rawMsg, "Invalid assignment") ||
        strstr(rawMsg, "Multiple starred") || strstr(rawMsg, "Loop body too large") ||
        strstr(rawMsg, "Too much code") || strstr(rawMsg, "Too many") ||
        strstr(rawMsg, "'yield' outside function") ||
        strstr(rawMsg, "'break' outside loop") ||
        strstr(rawMsg, "'continue' not properly in loop") ||
        strstr(rawMsg, "'return' outside function") ||
        strstr(rawMsg, "positional argument follows keyword argument") ||
        strstr(rawMsg, "Positional argument cannot follow keyword argument") ||
        strstr(rawMsg, "Rudy operator") ||
        strstr(rawMsg, "parameter without a default follows parameter with a default") ||
        strstr(rawMsg, "parameters cannot follow var-keyword parameter")) {
        return DIAG_CAT_SYNTAX;
    }
    if (strstr(rawMsg, "Undefined variable") || strstr(rawMsg, "NameError") ||
        strstr(rawMsg, "no binding for nonlocal") || strstr(rawMsg, "own initializer")) {
        return DIAG_CAT_NAME;
    }
    if (strstr(rawMsg, "Undefined property") || strstr(rawMsg, "AttributeError") ||
        strstr(rawMsg, "has no attribute") ||
        strstr(rawMsg, "has no method or attribute")) {
        return DIAG_CAT_ATTRIBUTE;
    }
    if (strstr(rawMsg, "ZeroDivisionError") || strstr(rawMsg, "division by zero") ||
        strstr(rawMsg, "modulo by zero")) {
        return DIAG_CAT_ZERO_DIVISION;
    }
    if (strstr(rawMsg, "IndexError") || strstr(rawMsg, "index out of range")) {
        return DIAG_CAT_INDEX;
    }
    if (strstr(rawMsg, "KeyError")) {
        return DIAG_CAT_KEY;
    }
    if (strstr(rawMsg, "takes exactly") || strstr(rawMsg, "requires") ||
        strstr(rawMsg, "expected 1 to 3 arguments") || strstr(rawMsg, "argument count")) {
        return DIAG_CAT_ARGUMENT;
    }
    if (strstr(rawMsg, "TypeError") || strstr(rawMsg, "Operands must be") ||
        strstr(rawMsg, "Unsupported operand") || strstr(rawMsg, "cannot unpack") ||
        strstr(rawMsg, "not iterable") || strstr(rawMsg, "not supported for this type")) {
        return DIAG_CAT_TYPE;
    }
    if (strstr(rawMsg, "ValueError") || strstr(rawMsg, "Cannot convert") ||
        strstr(rawMsg, "slice step cannot be zero")) {
        return DIAG_CAT_VALUE;
    }
    if (strstr(rawMsg, "ImportError") || strstr(rawMsg, "Could not open module")) {
        return DIAG_CAT_IMPORT;
    }
    if (strstr(rawMsg, "AssertionError") || strstr(rawMsg, "assert")) {
        return DIAG_CAT_ASSERT;
    }
    if (strstr(rawMsg, "maximum recursion depth") ||
        strstr(rawMsg, "the limit is too low") ||
        strstr(rawMsg, "recursive type alias evaluation")) {
        return DIAG_CAT_RECURSION;
    }
    return DIAG_CAT_RUNTIME;
}

const char* diagnosticCategoryName(DiagnosticCategory cat) {
    switch (cat) {
        case DIAG_CAT_SYNTAX: return "SyntaxError";
        case DIAG_CAT_INDENTATION: return "IndentationError";
        case DIAG_CAT_NAME: return "NameError";
        case DIAG_CAT_UNBOUND_LOCAL: return "UnboundLocalError";
        case DIAG_CAT_ATTRIBUTE: return "AttributeError";
        case DIAG_CAT_TYPE: return "TypeError";
        case DIAG_CAT_ARGUMENT: return "ArgumentError";
        case DIAG_CAT_INDEX: return "IndexError";
        case DIAG_CAT_KEY: return "KeyError";
        case DIAG_CAT_ZERO_DIVISION: return "ZeroDivisionError";
        case DIAG_CAT_VALUE: return "ValueError";
        case DIAG_CAT_IMPORT: return "ImportError";
        case DIAG_CAT_ASSERT: return "AssertionError";
        case DIAG_CAT_RECURSION: return "RecursionError";
        case DIAG_CAT_RUNTIME: default: return "RuntimeError";
    }
}

const char* diagnosticCategoryCode(DiagnosticCategory cat) {
    switch (cat) {
        case DIAG_CAT_SYNTAX: return "E0001";
        case DIAG_CAT_INDENTATION: return "E0002";
        case DIAG_CAT_NAME: return "E0101";
        case DIAG_CAT_UNBOUND_LOCAL: return "E0103";
        case DIAG_CAT_ATTRIBUTE: return "E0102";
        case DIAG_CAT_TYPE: return "E0201";
        case DIAG_CAT_ARGUMENT: return "E0301";
        case DIAG_CAT_INDEX: return "E0401";
        case DIAG_CAT_KEY: return "E0402";
        case DIAG_CAT_ZERO_DIVISION: return "E0501";
        case DIAG_CAT_VALUE: return "E0601";
        case DIAG_CAT_IMPORT: return "E0701";
        case DIAG_CAT_ASSERT: return "E0801";
        case DIAG_CAT_RECURSION: return "E0902";
        case DIAG_CAT_RUNTIME: default: return "E0901";
    }
}

int diagnosticLevenshtein(const char* s1, const char* s2) {
    if (!s1 || !s2) return 1000;
    int len1 = (int)strlen(s1);
    int len2 = (int)strlen(s2);
    if (len1 == 0) return len2;
    if (len2 == 0) return len1;
    if (len2 > 64) len2 = 64;

    int v0[65];
    int v1[65];
    for (int i = 0; i <= len2; i++) v0[i] = i;

    for (int i = 0; i < len1; i++) {
        v1[0] = i + 1;
        for (int j = 0; j < len2; j++) {
            int cost = (tolower((unsigned char)s1[i]) == tolower((unsigned char)s2[j])) ? 0 : 1;
            int del = v0[j + 1] + 1;
            int ins = v1[j] + 1;
            int sub = v0[j] + cost;
            int minVal = del < ins ? del : ins;
            v1[j + 1] = minVal < sub ? minVal : sub;
        }
        for (int j = 0; j <= len2; j++) v0[j] = v1[j];
    }
    return v0[len2];
}

const char* diagnosticFindBestMatch(const char* target, const char** candidates, int count, int maxDist) {
    if (!target || !candidates || count <= 0) return NULL;
    int bestDist = maxDist + 1;
    const char* bestMatch = NULL;

    for (int i = 0; i < count; i++) {
        if (!candidates[i]) continue;
        int dist = diagnosticLevenshtein(target, candidates[i]);
        if (dist < bestDist) {
            bestDist = dist;
            bestMatch = candidates[i];
        }
    }
    return (bestDist <= maxDist) ? bestMatch : NULL;
}

static const char* commonBuiltins[] = {
    "print", "len", "range", "str", "int", "float", "bool", "list",
    "dict", "set", "type", "abs", "min", "max", "sum", "input",
    "open", "round", "repr", "dir", "isinstance", "issubclass",
    "id", "hash", "enumerate", "zip", "map", "filter", "reversed", "sorted"
};

char* diagnosticSuggestGlobal(const char* target) {
    if (!target || target[0] == '\0') return NULL;
    int bestDist = 3;
    const char* bestCandidate = NULL;

    /* Check common builtins */
    const char* match = diagnosticFindBestMatch(target, commonBuiltins,
        (int)(sizeof(commonBuiltins) / sizeof(commonBuiltins[0])), 2);
    if (match) {
        bestCandidate = match;
        bestDist = diagnosticLevenshtein(target, match);
    }

    /* Check VM global table symbols */
    for (int i = 0; i < vm.globals.capacity; i++) {
        Entry* entry = &vm.globals.entries[i];
        if (entry->key != NULL && objStringChars(entry->key) != NULL) {
            int d = diagnosticLevenshtein(target, objStringChars(entry->key));
            if (d < bestDist && d <= 2) {
                bestDist = d;
                bestCandidate = objStringChars(entry->key);
            }
        }
    }

    if (bestCandidate != NULL) {
        size_t len = strlen(bestCandidate);
        char* res = (char*)malloc(len + 1);
        if (res) strcpy(res, bestCandidate);
        return res;
    }
    return NULL;
}

static const char* strMethods[] = {
    "upper", "lower", "strip", "lstrip", "rstrip", "split", "join",
    "replace", "startswith", "endswith", "find", "count", "format",
    "encode", "center", "ljust", "rjust", "title", "capitalize"
};

static const char* listMethods[] = {
    "append", "extend", "insert", "remove", "pop", "clear",
    "index", "count", "sort", "reverse", "copy"
};

static const char* dictMethods[] = {
    "get", "keys", "values", "items", "pop", "popitem",
    "update", "clear", "copy", "setdefault"
};

char* diagnosticSuggestProperty(Value receiver, const char* target) {
    if (!target || target[0] == '\0') return NULL;
    const char* match = NULL;

    if (IS_STRING(receiver)) {
        match = diagnosticFindBestMatch(target, strMethods,
            (int)(sizeof(strMethods) / sizeof(strMethods[0])), 2);
    } else if (IS_LIST(receiver)) {
        match = diagnosticFindBestMatch(target, listMethods,
            (int)(sizeof(listMethods) / sizeof(listMethods[0])), 2);
    } else if (IS_DICT(receiver)) {
        match = diagnosticFindBestMatch(target, dictMethods,
            (int)(sizeof(dictMethods) / sizeof(dictMethods[0])), 2);
    } else if (IS_INSTANCE(receiver)) {
        ObjInstance* inst = AS_INSTANCE(receiver);
        int bestDist = 3;
        const char* bestName = NULL;
        /* Check instance fields */
        for (int i = 0; i < inst->fields.capacity; i++) {
            Entry* e = &inst->fields.entries[i];
            if (e->key != NULL && objStringChars(e->key) != NULL) {
                int d = diagnosticLevenshtein(target, objStringChars(e->key));
                if (d < bestDist && d <= 2) {
                    bestDist = d;
                    bestName = objStringChars(e->key);
                }
            }
        }
        /* Check class methods */
        if (inst->klass != NULL) {
            for (int i = 0; i < inst->klass->methods.capacity; i++) {
                Entry* e = &inst->klass->methods.entries[i];
                if (e->key != NULL && objStringChars(e->key) != NULL) {
                    int d = diagnosticLevenshtein(target, objStringChars(e->key));
                    if (d < bestDist && d <= 2) {
                        bestDist = d;
                        bestName = objStringChars(e->key);
                    }
                }
            }
        }
        match = bestName;
    }

    if (match != NULL) {
        size_t len = strlen(match);
        char* res = (char*)malloc(len + 1);
        if (res) strcpy(res, match);
        return res;
    }
    return NULL;
}

char* diagnosticSuggestDictKey(ObjDict* dict, const char* target) {
    if (!dict || !target || target[0] == '\0') return NULL;
    int bestDist = 3;
    const char* bestKey = NULL;

    for (int i = 0; i < dict->capacity; i++) {
        DictEntry* e = &dict->entries[i];
        if (e->isOccupied && !e->isTombstone && IS_STRING(e->key)) {
            ObjString* s = AS_STRING(e->key);
            int d = diagnosticLevenshtein(target, objStringChars(s));
            if (d < bestDist && d <= 2) {
                bestDist = d;
                bestKey = objStringChars(s);
            }
        }
    }

    if (bestKey != NULL) {
        size_t len = strlen(bestKey);
        char* res = (char*)malloc(len + 1);
        if (res) strcpy(res, bestKey);
        return res;
    }
    return NULL;
}

/* Helper to fetch a single line from source buffer or file on disk */
static bool getSourceLine(const char* file, int targetLine, char* outBuf, size_t outBufSize) {
    if (targetLine <= 0 || outBufSize == 0) return false;
    outBuf[0] = '\0';

    /* First, check in-memory source */
    if (currentSourcePtr != NULL) {
        const char* p = currentSourcePtr;
        int curLine = 1;
        while (*p != '\0') {
            const char* lineStart = p;
            while (*p != '\0' && *p != '\n') p++;
            if (curLine == targetLine) {
                size_t len = (size_t)(p - lineStart);
                if (len > 0 && lineStart[len - 1] == '\r') len--;
                if (len >= outBufSize) len = outBufSize - 1;
                memcpy(outBuf, lineStart, len);
                outBuf[len] = '\0';
                return true;
            }
            if (*p == '\n') p++;
            curLine++;
        }
    }

    /* Fall back to reading file on disk */
    if (file != NULL && file[0] != '\0' && strcmp(file, "<script>") != 0 && strcmp(file, "<stdin>") != 0) {
        FILE* f = fopen(file, "r");
        if (f != NULL) {
            int curLine = 1;
            char lineBuf[1024];
            while (fgets(lineBuf, sizeof(lineBuf), f) != NULL) {
                if (curLine == targetLine) {
                    size_t len = strlen(lineBuf);
                    while (len > 0 && (lineBuf[len - 1] == '\n' || lineBuf[len - 1] == '\r')) {
                        lineBuf[--len] = '\0';
                    }
                    strncpy(outBuf, lineBuf, outBufSize - 1);
                    outBuf[outBufSize - 1] = '\0';
                    fclose(f);
                    return true;
                }
                curLine++;
            }
            fclose(f);
        }
    }
    return false;
}

/* Generate contextual Note and AI Remediation */
static void buildAiContext(DiagnosticCategory cat, const char* rawMsg, const char* tokenStr,
                           const char* suggestion, char* noteBuf, size_t noteSize,
                           char* aiRemBuf, size_t aiRemSize) {
    noteBuf[0] = '\0';
    aiRemBuf[0] = '\0';

    switch (cat) {
        case DIAG_CAT_INDENTATION:
        case DIAG_CAT_SYNTAX:
            if (strstr(rawMsg, "Expected ':'")) {
                snprintf(noteBuf, noteSize, "Block headers in Rudy ('if', 'for', 'while', 'def', 'class') must end with ':'.");
                snprintf(aiRemBuf, aiRemSize, "Append ':' to the end of the statement line before the indented body.");
            } else if (strstr(rawMsg, "Expected ')'")) {
                snprintf(noteBuf, noteSize, "Opening parenthesis '(' was not closed before line or expression end.");
                snprintf(aiRemBuf, aiRemSize, "Insert closing parenthesis ')' where parameter or expression list ends.");
            } else if (strstr(rawMsg, "Expected ']'")) {
                snprintf(noteBuf, noteSize, "Opening bracket '[' was not closed.");
                snprintf(aiRemBuf, aiRemSize, "Insert closing bracket ']' to finish list literal or subscript.");
            } else if (strstr(rawMsg, "Expected '}'")) {
                snprintf(noteBuf, noteSize, "Opening brace '{' was not closed.");
                snprintf(aiRemBuf, aiRemSize, "Insert closing brace '}' to finish dictionary or set literal.");
            } else if (strstr(rawMsg, "Invalid assignment")) {
                snprintf(noteBuf, noteSize, "Assignment target must be a variable, attribute, or subscriptable container.");
                snprintf(aiRemBuf, aiRemSize, "If comparison was intended, use '==' instead of single '='.");
            } else if (strstr(rawMsg, "parameter without a default")) {
                snprintf(noteBuf, noteSize, "Non-default positional parameters cannot follow parameters with default values.");
                snprintf(aiRemBuf, aiRemSize, "Move parameters without default values before any parameters with defaults, or make them keyword-only after '*'.");
            } else if (strstr(rawMsg, "parameters cannot follow var-keyword")) {
                snprintf(noteBuf, noteSize, "No parameters may appear after a '**kwargs' dictionary parameter.");
                snprintf(aiRemBuf, aiRemSize, "Move '**kwargs' to be the last parameter in the function signature.");
            } else if (strstr(rawMsg, "positional argument follows keyword argument")) {
                snprintf(noteBuf, noteSize, "Positional arguments cannot appear after keyword arguments in a function call.");
                snprintf(aiRemBuf, aiRemSize, "Move all positional arguments before keyword arguments or pass them as keyword arguments.");
            } else if (strstr(rawMsg, "'break' outside loop") || strstr(rawMsg, "'continue' not properly in loop")) {
                snprintf(noteBuf, noteSize, "Loop control keywords must be enclosed within an active 'for' or 'while' loop body.");
                snprintf(aiRemBuf, aiRemSize, "Move this statement inside a loop or guard it within loop control flow.");
            } else if (strstr(rawMsg, "'return' outside function")) {
                snprintf(noteBuf, noteSize, "The 'return' statement can only be used inside a function definition.");
                snprintf(aiRemBuf, aiRemSize, "Enclose the return statement within a 'def' function or use 'sys.exit()' for script termination.");
            } else if (strstr(rawMsg, "Rudy operator")) {
                snprintf(noteBuf, noteSize, "Rudy language syntax extensions are disabled when compiling in strict Python mode.");
                snprintf(aiRemBuf, aiRemSize, "Use standard Python 3.15 syntax or remove the --python flag to execute in Rudy mode.");
            } else {
                snprintf(noteBuf, noteSize, "The parser encountered an unexpected token structure.");
                snprintf(aiRemBuf, aiRemSize, "Review token syntax and ensure matching delimiters and Python-style indentation.");
            }
            break;
        case DIAG_CAT_NAME:
            snprintf(noteBuf, noteSize, "Identifier '%s' is not bound in local scope, closure upvalues, or globals.",
                     (tokenStr && tokenStr[0]) ? tokenStr : "name");
            if (suggestion != NULL && suggestion[0] != '\0') {
                snprintf(aiRemBuf, aiRemSize, "Replace '%s' with '%s' or declare it before reference.",
                         (tokenStr && tokenStr[0]) ? tokenStr : "name", suggestion);
            } else {
                snprintf(aiRemBuf, aiRemSize, "Declare or assign '%s' before referencing it, or check for typos.",
                         (tokenStr && tokenStr[0]) ? tokenStr : "name");
            }
            break;
        case DIAG_CAT_ATTRIBUTE:
            snprintf(noteBuf, noteSize, "Target object does not possess this property or method.");
            if (suggestion != NULL && suggestion[0] != '\0') {
                snprintf(aiRemBuf, aiRemSize, "Replace attribute with '%s' or inspect object with 'dir(obj)'.", suggestion);
            } else {
                snprintf(aiRemBuf, aiRemSize, "Check attribute spelling or verify the object type at runtime.");
            }
            break;
        case DIAG_CAT_TYPE:
            snprintf(noteBuf, noteSize, "Operation not supported between incompatible data types.");
            snprintf(aiRemBuf, aiRemSize, "Convert operands explicitly using 'str()', 'int()', 'float()', or 'list()'.");
            break;
        case DIAG_CAT_INDEX:
            snprintf(noteBuf, noteSize, "Subscript index exceeds container boundaries.");
            snprintf(aiRemBuf, aiRemSize, "Guard index access with '0 <= index < len(container)'.");
            break;
        case DIAG_CAT_KEY:
            snprintf(noteBuf, noteSize, "Key does not exist in the dictionary map.");
            if (suggestion != NULL && suggestion[0] != '\0') {
                snprintf(aiRemBuf, aiRemSize, "Use existing key '%s' or use 'dict.get(key, default)' to handle missing keys safely.", suggestion);
            } else {
                snprintf(aiRemBuf, aiRemSize, "Use 'dict.get(key, default)' or verify key membership with 'key in dict'.");
            }
            break;
        case DIAG_CAT_ZERO_DIVISION:
            snprintf(noteBuf, noteSize, "Division or modulo with a zero divisor is mathematically undefined.");
            snprintf(aiRemBuf, aiRemSize, "Add zero-check guard 'if divisor != 0:' before division.");
            break;
        case DIAG_CAT_ARGUMENT:
            snprintf(noteBuf, noteSize, "Function call arity does not match parameter requirements.");
            snprintf(aiRemBuf, aiRemSize, "Verify function signature and provide required arguments.");
            break;
        case DIAG_CAT_VALUE:
            snprintf(noteBuf, noteSize, "Supplied value could not be parsed or processed in this context.");
            snprintf(aiRemBuf, aiRemSize, "Validate input value format before passing to conversion function.");
            break;
        case DIAG_CAT_IMPORT:
            snprintf(noteBuf, noteSize, "Module file could not be located in workspace or library paths.");
            snprintf(aiRemBuf, aiRemSize, "Verify module filename or install missing packages with 'rudy pkg install'.");
            break;
        default:
            snprintf(noteBuf, noteSize, "Unhandled runtime exception occurred during execution.");
            snprintf(aiRemBuf, aiRemSize, "Catch exception with 'try ... except:' or inspect stack trace lines.");
            break;
    }
}

/* Escape a string for JSON output */
static void printJsonEscaped(FILE* stream, const char* s) {
    if (!s) return;
    for (const char* p = s; *p; p++) {
        switch (*p) {
            case '"': fputs("\\\"", stream); break;
            case '\\': fputs("\\\\", stream); break;
            case '\b': fputs("\\b", stream); break;
            case '\f': fputs("\\f", stream); break;
            case '\n': fputs("\\n", stream); break;
            case '\r': fputs("\\r", stream); break;
            case '\t': fputs("\\t", stream); break;
            default:
                if ((unsigned char)*p < 0x20) {
                    fprintf(stream, "\\u%04x", (unsigned char)*p);
                } else {
                    fputc(*p, stream);
                }
                break;
        }
    }
}

/* ---- P3-3 (Task 36): compile-error collector --------------------- */
#define DIAG_COLLECT_MAX 64
typedef struct { int line; int col; char* msg; } DiagCollected;
static bool g_diagCollectorActive = false;
static DiagCollected g_diagCollected[DIAG_COLLECT_MAX];
static int g_diagCollectedCount = 0;

static bool diagCollectorActive(void) { return g_diagCollectorActive; }

static void diagCollectorAppend(int line, int col, const char* rawMsg) {
    if (g_diagCollectedCount >= DIAG_COLLECT_MAX) return;
    DiagCollected* slot = &g_diagCollected[g_diagCollectedCount];
    slot->line = line;
    slot->col = col;
    if (rawMsg != NULL) {
        size_t n = strlen(rawMsg) + 1;
        slot->msg = (char*)malloc(n);
        if (slot->msg != NULL) memcpy(slot->msg, rawMsg, n);
    } else {
        slot->msg = NULL;
    }
    g_diagCollectedCount++;
}

void diagnosticCollectorBegin(void) {
    for (int i = 0; i < g_diagCollectedCount; i++) free(g_diagCollected[i].msg);
    g_diagCollectedCount = 0;
    g_diagCollectorActive = true;
}

void diagnosticCollectorEnd(void) { g_diagCollectorActive = false; }

int diagnosticCollectorCount(void) { return g_diagCollectedCount; }

bool diagnosticCollectorGet(int index, int* line, int* col,
                            char* msgBuf, size_t msgCap) {
    if (index < 0 || index >= g_diagCollectedCount) return false;
    DiagCollected* c = &g_diagCollected[index];
    if (line != NULL) *line = c->line;
    if (col != NULL) *col = c->col;
    if (msgBuf != NULL && msgCap > 0) {
        if (c->msg != NULL) snprintf(msgBuf, msgCap, "%s", c->msg);
        else msgBuf[0] = '\0';
    }
    return true;
}

void diagnosticReportCompileError(const char* file, int line, int col,
                                  const char* tokenStr, int tokenLen, const char* rawMsg) {
    diagnosticInit();
    /* P3-3 (Task 36): when the tooling collector is active, capture
     * the structured error instead of rendering it to stderr. */
    if (diagCollectorActive()) {
        diagCollectorAppend(line, col, rawMsg);
        return;
    }
    const char* filename = (file && file[0]) ? file : currentFileBuf;
    DiagnosticCategory cat = diagnosticClassify(rawMsg);
    const char* catName = diagnosticCategoryName(cat);
    const char* catCode = diagnosticCategoryCode(cat);

    char tokBuf[128] = {0};
    if (tokenStr && tokenLen > 0) {
        int copyLen = tokenLen < 127 ? tokenLen : 127;
        memcpy(tokBuf, tokenStr, copyLen);
        tokBuf[copyLen] = '\0';
    }

    char lineSnippet[1024] = {0};
    getSourceLine(filename, line, lineSnippet, sizeof(lineSnippet));

    char* suggestion = NULL;
    if (cat == DIAG_CAT_NAME && tokBuf[0] != '\0') {
        suggestion = diagnosticSuggestGlobal(tokBuf);
    }

    char note[512] = {0};
    char aiRem[512] = {0};
    buildAiContext(cat, rawMsg, tokBuf, suggestion, note, sizeof(note), aiRem, sizeof(aiRem));

    if (currentFormat == DIAG_FORMAT_JSON) {
        fprintf(stderr, "{\"status\":\"error\",\"code\":\"%s\",\"category\":\"%s\",\"message\":\"", catCode, catName);
        printJsonEscaped(stderr, rawMsg);
        fprintf(stderr, "\",\"file\":\"");
        printJsonEscaped(stderr, filename);
        fprintf(stderr, "\",\"line\":%d,\"column\":%d,\"snippet\":\"", line, col);
        printJsonEscaped(stderr, lineSnippet);
        fprintf(stderr, "\",\"suggestion\":%s%s%s,\"note\":\"",
                suggestion ? "\"" : "null", suggestion ? suggestion : "", suggestion ? "\"" : "");
        printJsonEscaped(stderr, note);
        fprintf(stderr, "\",\"ai_remediation\":\"");
        printJsonEscaped(stderr, aiRem);
        fprintf(stderr, "\"}\n");
        if (suggestion) free(suggestion);
        return;
    }

    if (currentFormat == DIAG_FORMAT_PLAIN) {
        fprintf(stderr, "[line %d, col %d] Error", line, col);
        if (tokBuf[0] != '\0') fprintf(stderr, " at '%s'", tokBuf);
        fprintf(stderr, ": %s\n", rawMsg);
        if (suggestion) free(suggestion);
        return;
    }

    /* FORMAT_RICH and FORMAT_AI */
    fprintf(stderr, "\nError[%s]: %s: %s\n", catCode, catName, rawMsg);
    fprintf(stderr, "  --> %s:%d:%d\n", filename, line, col);
    fprintf(stderr, "   |\n");

    if (lineSnippet[0] != '\0') {
        fprintf(stderr, "%4d | %s\n", line, lineSnippet);
        fprintf(stderr, "   | ");
        int indent = col > 1 ? col - 1 : 0;
        for (int i = 0; i < indent; i++) fputc(' ', stderr);
        int underline = (tokenLen > 1) ? tokenLen : 1;
        for (int i = 0; i < underline; i++) fputc('^', stderr);
        fprintf(stderr, "\n");
    } else {
        fprintf(stderr, "%4d | (source line unavailable)\n", line);
    }
    fprintf(stderr, "   |\n");

    if (note[0] != '\0') {
        fprintf(stderr, "   = Note: %s\n", note);
    }
    if (suggestion != NULL && suggestion[0] != '\0') {
        fprintf(stderr, "   = Suggestion: Did you mean '%s'?\n", suggestion);
    }
    if (aiRem[0] != '\0') {
        fprintf(stderr, "   = AI-Remediation: %s\n", aiRem);
    }

    if (currentFormat == DIAG_FORMAT_AI) {
        fprintf(stderr, "\n<<<AI_DIAGNOSTIC>>>\n");
        fprintf(stderr, "{\n");
        fprintf(stderr, "  \"category\": \"%s\",\n", catName);
        fprintf(stderr, "  \"code\": \"%s\",\n", catCode);
        fprintf(stderr, "  \"message\": \"");
        printJsonEscaped(stderr, rawMsg);
        fprintf(stderr, "\",\n");
        fprintf(stderr, "  \"file\": \"");
        printJsonEscaped(stderr, filename);
        fprintf(stderr, "\",\n");
        fprintf(stderr, "  \"line\": %d,\n", line);
        fprintf(stderr, "  \"column\": %d,\n", col);
        fprintf(stderr, "  \"snippet\": \"");
        printJsonEscaped(stderr, lineSnippet);
        fprintf(stderr, "\",\n");
        fprintf(stderr, "  \"suggestion\": %s%s%s,\n",
                suggestion ? "\"" : "null", suggestion ? suggestion : "", suggestion ? "\"" : "");
        fprintf(stderr, "  \"note\": \"");
        printJsonEscaped(stderr, note);
        fprintf(stderr, "\",\n");
        fprintf(stderr, "  \"remediation\": \"");
        printJsonEscaped(stderr, aiRem);
        fprintf(stderr, "\"\n");
        fprintf(stderr, "}\n");
        fprintf(stderr, "<<<END_AI_DIAGNOSTIC>>>\n");
    }

    if (suggestion) free(suggestion);
}

void diagnosticReportRuntimeError(const char* rawMsg, Value exVal) {
    (void)exVal;
    diagnosticInit();
    const char* filename = currentFileBuf;
    DiagnosticCategory cat = diagnosticClassify(rawMsg);
    const char* catName = diagnosticCategoryName(cat);
    const char* catCode = diagnosticCategoryCode(cat);

    int topErrorLine = 0;
    const char* topErrorFn = "script";

    if (vm.frameCount > 0) {
        CallFrame* topFrame = &vm.frames[vm.frameCount - 1];
        ObjFunction* fn = topFrame->closure->function;
        size_t inst = topFrame->ip - fn->chunk.code - 1;
        topErrorLine = (inst < (size_t)fn->chunk.count) ? fn->chunk.lines[inst] : 0;
        if (fn->name != NULL) topErrorFn = objStringChars(fn->name);
    }

    char lineSnippet[1024] = {0};
    getSourceLine(filename, topErrorLine, lineSnippet, sizeof(lineSnippet));

    /* Check suggestions for typos in rawMsg */
    char* suggestion = NULL;
    char targetIdent[128] = {0};
    const char* q1 = strchr(rawMsg, '\'');
    if (q1 != NULL) {
        const char* q2 = strchr(q1 + 1, '\'');
        if (q2 != NULL) {
            size_t idLen = (size_t)(q2 - q1 - 1);
            if (idLen > 0 && idLen < 127) {
                memcpy(targetIdent, q1 + 1, idLen);
                targetIdent[idLen] = '\0';
            }
        }
    }

    if (cat == DIAG_CAT_NAME && targetIdent[0] != '\0') {
        suggestion = diagnosticSuggestGlobal(targetIdent);
    } else if (cat == DIAG_CAT_ATTRIBUTE && targetIdent[0] != '\0') {
        /* If receiver is on stack, suggest */
        Value rec = (vm.stackTop > vm.stack) ? *(vm.stackTop - 1) : NONE_VAL;
        suggestion = diagnosticSuggestProperty(rec, targetIdent);
    }

    char note[512] = {0};
    char aiRem[512] = {0};
    buildAiContext(cat, rawMsg, targetIdent, suggestion, note, sizeof(note), aiRem, sizeof(aiRem));

    if (currentFormat == DIAG_FORMAT_JSON) {
        fprintf(stderr, "{\"status\":\"error\",\"code\":\"%s\",\"category\":\"%s\",\"message\":\"", catCode, catName);
        printJsonEscaped(stderr, rawMsg);
        fprintf(stderr, "\",\"file\":\"");
        printJsonEscaped(stderr, filename);
        fprintf(stderr, "\",\"line\":%d,\"function\":\"%s\",\"snippet\":\"", topErrorLine, topErrorFn);
        printJsonEscaped(stderr, lineSnippet);
        fprintf(stderr, "\",\"suggestion\":%s%s%s,\"note\":\"",
                suggestion ? "\"" : "null", suggestion ? suggestion : "", suggestion ? "\"" : "");
        printJsonEscaped(stderr, note);
        fprintf(stderr, "\",\"ai_remediation\":\"");
        printJsonEscaped(stderr, aiRem);
        fprintf(stderr, "\"}\n");
        if (suggestion) free(suggestion);
        return;
    }

    if (currentFormat == DIAG_FORMAT_PLAIN) {
        fprintf(stderr, "Unhandled Exception: %s\n", rawMsg);
        for (int i = vm.frameCount - 1; i >= 0; i--) {
            CallFrame* frame = &vm.frames[i];
            ObjFunction* function = frame->closure->function;
            size_t instruction = frame->ip - function->chunk.code - 1;
            int line = (instruction < (size_t)function->chunk.count) ? function->chunk.lines[instruction] : 0;
            fprintf(stderr, "  [line %d] in %s\n", line, function->name ? objStringChars(function->name) : "script");
        }
        if (suggestion) free(suggestion);
        return;
    }

    /* FORMAT_RICH and FORMAT_AI */
    fprintf(stderr, "\nUnhandled Exception[%s]: %s: %s\n", catCode, catName, rawMsg);
    fprintf(stderr, "  --> %s:%d (in %s)\n", filename, topErrorLine, topErrorFn);
    fprintf(stderr, "   |\n");

    if (lineSnippet[0] != '\0') {
        fprintf(stderr, "%4d | %s\n", topErrorLine, lineSnippet);
        fprintf(stderr, "   |\n");
    }

    if (note[0] != '\0') {
        fprintf(stderr, "   = Note: %s\n", note);
    }
    if (suggestion != NULL && suggestion[0] != '\0') {
        fprintf(stderr, "   = Suggestion: Did you mean '%s'?\n", suggestion);
    }
    if (aiRem[0] != '\0') {
        fprintf(stderr, "   = AI-Remediation: %s\n", aiRem);
    }

    if (IS_INSTANCE(exVal)) {
        ObjInstance* inst = AS_INSTANCE(exVal);
        Value notesVal;
        if (tableGet(&inst->fields, copyString("__notes__", 9), &notesVal) && IS_LIST(notesVal)) {
            ObjList* notes = AS_LIST(notesVal);
            for (int i = 0; i < notes->items.count; i++) {
                char* noteStr = valueToStringAlloc(notes->items.values[i]);
                if (noteStr) {
                    fprintf(stderr, "   = Note: %s\n", noteStr);
                    free(noteStr);
                }
            }
        }
    }

    /* Print stack frames */
    fprintf(stderr, "\nCall Stack Trace (most recent call first):\n");
    for (int i = vm.frameCount - 1; i >= 0; i--) {
        CallFrame* frame = &vm.frames[i];
        ObjFunction* function = frame->closure->function;
        size_t instruction = frame->ip - function->chunk.code - 1;
        int line = (instruction < (size_t)function->chunk.count) ? function->chunk.lines[instruction] : 0;
        fprintf(stderr, "  [%d] line %d in %s\n", i, line, function->name ? objStringChars(function->name) : "<script>");
    }

    if (currentFormat == DIAG_FORMAT_AI) {
        fprintf(stderr, "\n<<<AI_DIAGNOSTIC>>>\n");
        fprintf(stderr, "{\n");
        fprintf(stderr, "  \"category\": \"%s\",\n", catName);
        fprintf(stderr, "  \"code\": \"%s\",\n", catCode);
        fprintf(stderr, "  \"message\": \"");
        printJsonEscaped(stderr, rawMsg);
        fprintf(stderr, "\",\n");
        fprintf(stderr, "  \"file\": \"");
        printJsonEscaped(stderr, filename);
        fprintf(stderr, "\",\n");
        fprintf(stderr, "  \"line\": %d,\n", topErrorLine);
        fprintf(stderr, "  \"function\": \"%s\",\n", topErrorFn);
        fprintf(stderr, "  \"snippet\": \"");
        printJsonEscaped(stderr, lineSnippet);
        fprintf(stderr, "\",\n");
        fprintf(stderr, "  \"suggestion\": %s%s%s,\n",
                suggestion ? "\"" : "null", suggestion ? suggestion : "", suggestion ? "\"" : "");
        fprintf(stderr, "  \"note\": \"");
        printJsonEscaped(stderr, note);
        fprintf(stderr, "\",\n");
        fprintf(stderr, "  \"remediation\": \"");
        printJsonEscaped(stderr, aiRem);
        fprintf(stderr, "\"\n");
        fprintf(stderr, "}\n");
        fprintf(stderr, "<<<END_AI_DIAGNOSTIC>>>\n");
    }

    if (suggestion) free(suggestion);
}
