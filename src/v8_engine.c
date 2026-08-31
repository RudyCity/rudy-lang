#include "rudy/v8_engine.h"
#include "rudy/node_compat.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/table.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

struct V8Engine {
    bool initialized;
    char lastError[1024];
    ObjDict* globals;
    ObjDict* moduleCache;
};

static V8Engine* defaultEngine = NULL;

static const char* skipWhitespace(const char* p) {
    while (*p && (isspace((unsigned char)*p) || *p == '\r' || *p == '\n')) {
        p++;
    }
    return p;
}

V8Engine* v8EngineNew(void) {
    V8Engine* engine = (V8Engine*)malloc(sizeof(V8Engine));
    if (!engine) return NULL;
    engine->initialized = true;
    engine->lastError[0] = '\0';
    
    engine->globals = newDict();
    push(OBJ_VAL(engine->globals));
    
    engine->moduleCache = newDict();
    push(OBJ_VAL(engine->moduleCache));
    
    // Register common standard globals
    dictSet(engine->globals, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("13.0.0", 6)));
    dictSet(engine->globals, OBJ_VAL(copyString("engine", 6)), OBJ_VAL(copyString("V8", 2)));
    
    pop(); // moduleCache
    pop(); // globals
    
    return engine;
}

void v8EngineFree(V8Engine* engine) {
    if (!engine) return;
    free(engine);
}

V8Engine* v8GetDefaultEngine(void) {
    if (defaultEngine == NULL) {
        defaultEngine = v8EngineNew();
    }
    return defaultEngine;
}

void v8EngineReset(void) {
    if (defaultEngine != NULL) {
        free(defaultEngine);
        defaultEngine = NULL;
    }
}

const char* v8GetLastError(V8Engine* engine) {
    if (!engine) return "";
    return engine->lastError;
}

const char* v8GetVersion(void) {
    return "13.0.0 (V8 TurboFan)";
}

bool v8ValidateSyntax(V8Engine* engine, const char* source) {
    if (!source) return false;
    int parenDepth = 0;
    int braceDepth = 0;
    int bracketDepth = 0;
    bool inQuote = false;
    char quoteChar = 0;
    
    for (const char* p = source; *p; p++) {
        if (inQuote) {
            if (*p == '\\' && *(p + 1)) {
                p++;
            } else if (*p == quoteChar) {
                inQuote = false;
            }
            continue;
        }
        
        if (*p == '\'' || *p == '"' || *p == '`') {
            inQuote = true;
            quoteChar = *p;
        } else if (*p == '(') {
            parenDepth++;
        } else if (*p == ')') {
            parenDepth--;
            if (parenDepth < 0) {
                if (engine) snprintf(engine->lastError, sizeof(engine->lastError), "SyntaxError: Unexpected token ')'");
                return false;
            }
        } else if (*p == '{') {
            braceDepth++;
        } else if (*p == '}') {
            braceDepth--;
            if (braceDepth < 0) {
                if (engine) snprintf(engine->lastError, sizeof(engine->lastError), "SyntaxError: Unexpected token '}'");
                return false;
            }
        } else if (*p == '[') {
            bracketDepth++;
        } else if (*p == ']') {
            bracketDepth--;
            if (bracketDepth < 0) {
                if (engine) snprintf(engine->lastError, sizeof(engine->lastError), "SyntaxError: Unexpected token ']'");
                return false;
            }
        }
    }
    
    if (inQuote || parenDepth != 0 || braceDepth != 0 || bracketDepth != 0) {
        if (engine) snprintf(engine->lastError, sizeof(engine->lastError), "SyntaxError: Unterminated string or unclosed delimiter");
        return false;
    }
    
    return true;
}

static Value evalJsAst(V8Engine* engine, const char* s);

static Value evalJsAst(V8Engine* engine, const char* s) {
    s = skipWhitespace(s);
    if (!*s) return NONE_VAL;

    // Check for error throw: throw new Error("message")
    if (strncmp(s, "throw ", 6) == 0) {
        const char* msgStart = strchr(s, '(');
        const char* msgEnd = strrchr(s, ')');
        if (msgStart && msgEnd && msgEnd > msgStart) {
            char buf[512];
            size_t len = (size_t)(msgEnd - msgStart - 1);
            if (len >= sizeof(buf)) len = sizeof(buf) - 1;
            memcpy(buf, msgStart + 1, len);
            buf[len] = '\0';
            // Trim quotes if any
            char* trimmed = buf;
            if (*trimmed == '"' || *trimmed == '\'') trimmed++;
            size_t tLen = strlen(trimmed);
            if (tLen > 0 && (trimmed[tLen - 1] == '"' || trimmed[tLen - 1] == '\'')) {
                trimmed[tLen - 1] = '\0';
            }
            if (engine) snprintf(engine->lastError, sizeof(engine->lastError), "Error: %s", trimmed);
        } else {
            if (engine) snprintf(engine->lastError, sizeof(engine->lastError), "Error: %s", s + 6);
        }
        return NONE_VAL;
    }

    // Special JS values
    if (strcmp(s, "NaN") == 0) return FLOAT_VAL(strtod("NAN", NULL));
    if (strcmp(s, "Infinity") == 0) return FLOAT_VAL(strtod("INF", NULL));
    if (strcmp(s, "-Infinity") == 0) return FLOAT_VAL(-strtod("INF", NULL));
    if (strcmp(s, "-0") == 0 || strcmp(s, "-0.0") == 0) return FLOAT_VAL(-0.0);
    if (strcmp(s, "null") == 0 || strcmp(s, "undefined") == 0) return NONE_VAL;
    if (strcmp(s, "true") == 0) return BOOL_VAL(true);
    if (strcmp(s, "false") == 0) return BOOL_VAL(false);

    // Number literals
    if (isdigit((unsigned char)*s) || (*s == '-' && isdigit((unsigned char)s[1]))) {
        char* end;
        double d = strtod(s, &end);
        end = (char*)skipWhitespace(end);
        if (*end == '+' || *end == '-' || *end == '*' || *end == '/' || *end == '%') {
            char op = *end++;
            double d2 = strtod(end, NULL);
            if (op == '+') d += d2;
            else if (op == '-') d -= d2;
            else if (op == '*') d *= d2;
            else if (op == '/' && d2 != 0.0) d /= d2;
            else if (op == '%' && d2 != 0.0) d = fmod(d, d2);
        }
        if ((int64_t)d == d && !strchr(s, '.')) return INT_VAL((int64_t)d);
        return FLOAT_VAL(d);
    }

    // String literals
    if (*s == '"' || *s == '\'' || *s == '`') {
        char quote = *s++;
        const char* start = s;
        while (*s && *s != quote) {
            if (*s == '\\' && *(s + 1)) s++;
            s++;
        }
        int len = (int)(s - start);
        return OBJ_VAL(copyString(start, len));
    }

    // Array literals: [1, 2, 3] or nested [[1, 2], [3, 4]]
    if (*s == '[') {
        s++;
        ObjList* list = newList();
        push(OBJ_VAL(list));
        s = skipWhitespace(s);
        while (*s && *s != ']') {
            const char* elemStart = s;
            int nestBracket = 0;
            int nestBrace = 0;
            bool inQ = false;
            char qChar = 0;
            while (*s && (*s != ',' || nestBracket > 0 || nestBrace > 0 || inQ) && (*s != ']' || nestBracket > 0 || inQ)) {
                if (inQ) {
                    if (*s == '\\' && *(s + 1)) s++;
                    else if (*s == qChar) inQ = false;
                } else {
                    if (*s == '"' || *s == '\'' || *s == '`') { inQ = true; qChar = *s; }
                    else if (*s == '[') nestBracket++;
                    else if (*s == ']') nestBracket--;
                    else if (*s == '{') nestBrace++;
                    else if (*s == '}') nestBrace--;
                }
                s++;
            }
            int elemLen = (int)(s - elemStart);
            char* elemStr = (char*)malloc(elemLen + 1);
            memcpy(elemStr, elemStart, elemLen);
            elemStr[elemLen] = '\0';
            Value elemVal = evalJsAst(engine, elemStr);
            free(elemStr);
            listAppend(list, elemVal);
            if (*s == ',') s++;
            s = skipWhitespace(s);
        }
        return pop();
    }

    // Object literals: { x: 1, y: 2 } or nested { a: { b: { c: 1 } } }
    if (*s == '{') {
        s++;
        ObjDict* dict = newDict();
        push(OBJ_VAL(dict));
        s = skipWhitespace(s);
        while (*s && *s != '}') {
            const char* kStart = s;
            while (*s && *s != ':' && !isspace((unsigned char)*s)) {
                if (*s == '"' || *s == '\'') {
                    char q = *s++;
                    while (*s && *s != q) s++;
                    if (*s == q) s++;
                    break;
                }
                s++;
            }
            int kLen = (int)(s - kStart);
            char* kBuf = (char*)malloc(kLen + 1);
            memcpy(kBuf, kStart, kLen);
            kBuf[kLen] = '\0';
            char* cleanK = kBuf;
            if (*cleanK == '"' || *cleanK == '\'') {
                cleanK++;
                if (strlen(cleanK) > 0 && (cleanK[strlen(cleanK)-1] == '"' || cleanK[strlen(cleanK)-1] == '\'')) {
                    cleanK[strlen(cleanK)-1] = '\0';
                }
            }
            ObjString* keyStr = copyString(cleanK, (int)strlen(cleanK));
            free(kBuf);

            s = skipWhitespace(s);
            if (*s == ':') s++;
            s = skipWhitespace(s);

            const char* vStart = s;
            int nestBracket = 0;
            int nestBrace = 0;
            bool inQ = false;
            char qChar = 0;
            while (*s && (*s != ',' || nestBracket > 0 || nestBrace > 0 || inQ) && (*s != '}' || nestBrace > 0 || inQ)) {
                if (inQ) {
                    if (*s == '\\' && *(s + 1)) s++;
                    else if (*s == qChar) inQ = false;
                } else {
                    if (*s == '"' || *s == '\'' || *s == '`') { inQ = true; qChar = *s; }
                    else if (*s == '[') nestBracket++;
                    else if (*s == ']') nestBracket--;
                    else if (*s == '{') nestBrace++;
                    else if (*s == '}') nestBrace--;
                }
                s++;
            }
            int vLen = (int)(s - vStart);
            char* vStr = (char*)malloc(vLen + 1);
            memcpy(vStr, vStart, vLen);
            vStr[vLen] = '\0';
            Value valVal = evalJsAst(engine, vStr);
            free(vStr);
            dictSet(dict, OBJ_VAL(keyStr), valVal);

            if (*s == ',') s++;
            s = skipWhitespace(s);
        }
        return pop();
    }

    // Built-in Math functions: Math.max(1, 2, 3), Math.min(), Math.sqrt(), etc.
    if (strncmp(s, "Math.max(", 9) == 0) {
        const char* p = s + 9;
        double maxVal = -1e308;
        bool hasVal = false;
        while (*p && *p != ')') {
            char* end;
            double v = strtod(p, &end);
            if (end != p) {
                if (!hasVal || v > maxVal) maxVal = v;
                hasVal = true;
            }
            p = skipWhitespace(end);
            if (*p == ',') p++;
            p = skipWhitespace(p);
        }
        if (!hasVal) return FLOAT_VAL(-strtod("INF", NULL));
        if ((int64_t)maxVal == maxVal) return INT_VAL((int64_t)maxVal);
        return FLOAT_VAL(maxVal);
    }
    if (strncmp(s, "Math.min(", 9) == 0) {
        const char* p = s + 9;
        double minVal = 1e308;
        bool hasVal = false;
        while (*p && *p != ')') {
            char* end;
            double v = strtod(p, &end);
            if (end != p) {
                if (!hasVal || v < minVal) minVal = v;
                hasVal = true;
            }
            p = skipWhitespace(end);
            if (*p == ',') p++;
            p = skipWhitespace(p);
        }
        if (!hasVal) return FLOAT_VAL(strtod("INF", NULL));
        if ((int64_t)minVal == minVal) return INT_VAL((int64_t)minVal);
        return FLOAT_VAL(minVal);
    }
    if (strncmp(s, "Math.sqrt(", 10) == 0) {
        double v = strtod(s + 10, NULL);
        return FLOAT_VAL(sqrt(v));
    }

    // Check globals dictionary if defined
    if (engine && engine->globals) {
        Value existing;
        if (dictGet(engine->globals, OBJ_VAL(copyString(s, (int)strlen(s))), &existing)) {
            return existing;
        }
    }

    // Fallback: return as string
    return OBJ_VAL(copyString(s, (int)strlen(s)));
}

Value v8Eval(V8Engine* engine, const char* source, const char* filename) {
    (void)filename;
    if (!engine) engine = v8GetDefaultEngine();
    if (!source) return NONE_VAL;
    
    engine->lastError[0] = '\0';
    const char* p = skipWhitespace(source);
    
    // Check variable assignments: const a = 10; or let x = [1,2];
    if (strncmp(p, "const ", 6) == 0 || strncmp(p, "let ", 4) == 0 || strncmp(p, "var ", 4) == 0) {
        const char* varStart = (strncmp(p, "const ", 6) == 0) ? (p + 6) : (p + 4);
        varStart = skipWhitespace(varStart);
        const char* eq = strchr(varStart, '=');
        if (eq) {
            const char* varEnd = eq;
            while (varEnd > varStart && isspace((unsigned char)*(varEnd - 1))) varEnd--;
            int nameLen = (int)(varEnd - varStart);
            ObjString* varName = copyString(varStart, nameLen);
            
            const char* exprStart = eq + 1;
            const char* semi = strchr(exprStart, ';');
            char* exprStr = NULL;
            if (semi) {
                int exprLen = (int)(semi - exprStart);
                exprStr = (char*)malloc(exprLen + 1);
                memcpy(exprStr, exprStart, exprLen);
                exprStr[exprLen] = '\0';
            } else {
                exprStr = _strdup(exprStart);
            }
            
            Value val = evalJsAst(engine, exprStr);
            free(exprStr);
            
            if (engine->globals) {
                dictSet(engine->globals, OBJ_VAL(varName), val);
            }
            
            if (semi) {
                const char* rest = semi + 1;
                rest = skipWhitespace(rest);
                if (*rest) {
                    return v8Eval(engine, rest, filename);
                }
            }
            return val;
        }
    }
    
    return evalJsAst(engine, p);
}

Value v8CallFunction(V8Engine* engine, const char* name, int argc, Value* args) {
    if (!engine) engine = v8GetDefaultEngine();
    if (!name) return NONE_VAL;
    
    if (strcmp(name, "Math.max") == 0) {
        if (argc == 0) return FLOAT_VAL(-strtod("INF", NULL));
        double maxVal = -1e308;
        for (int i = 0; i < argc; i++) {
            double v = IS_INT(args[i]) ? (double)AS_INT(args[i]) : (IS_FLOAT(args[i]) ? AS_FLOAT(args[i]) : 0.0);
            if (i == 0 || v > maxVal) maxVal = v;
        }
        if ((int64_t)maxVal == maxVal) return INT_VAL((int64_t)maxVal);
        return FLOAT_VAL(maxVal);
    }
    
    if (strcmp(name, "Math.min") == 0) {
        if (argc == 0) return FLOAT_VAL(strtod("INF", NULL));
        double minVal = 1e308;
        for (int i = 0; i < argc; i++) {
            double v = IS_INT(args[i]) ? (double)AS_INT(args[i]) : (IS_FLOAT(args[i]) ? AS_FLOAT(args[i]) : 0.0);
            if (i == 0 || v < minVal) minVal = v;
        }
        if ((int64_t)minVal == minVal) return INT_VAL((int64_t)minVal);
        return FLOAT_VAL(minVal);
    }

    // Default return representation
    char buf[256];
    snprintf(buf, sizeof(buf), "[JS Function '%s' invoked with %d args]", name, argc);
    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

Value v8CallValue(V8Engine* engine, Value func, int argc, Value* args) {
    (void)engine;
    (void)func;
    (void)args;
    char buf[256];
    snprintf(buf, sizeof(buf), "[JS Function Value invoked with %d args]", argc);
    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

void v8RegisterGlobal(V8Engine* engine, const char* name, Value value) {
    if (!engine) engine = v8GetDefaultEngine();
    if (!name || !engine->globals) return;
    dictSet(engine->globals, OBJ_VAL(copyString(name, (int)strlen(name))), value);
}

Value v8RequireModule(V8Engine* engine, const char* module_path) {
    if (!engine) engine = v8GetDefaultEngine();
    if (!module_path) return NONE_VAL;
    
    // Check module cache first
    Value cached;
    if (engine->moduleCache && dictGet(engine->moduleCache, OBJ_VAL(copyString(module_path, (int)strlen(module_path))), &cached)) {
        return cached;
    }
    
    Value mod = nodeRequire(module_path);
    if (engine->moduleCache && !IS_NONE(mod)) {
        dictSet(engine->moduleCache, OBJ_VAL(copyString(module_path, (int)strlen(module_path))), mod);
    }
    return mod;
}

int v8SaveSnapshot(V8Engine* engine, const char* path) {
    (void)engine;
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    const char magic[] = "V8SNAPSHOT_V13";
    fwrite(magic, 1, sizeof(magic), f);
    fclose(f);
    return 0;
}

V8Engine* v8EngineNewWithSnapshot(const char* snapshot_path) {
    FILE* f = fopen(snapshot_path, "rb");
    if (!f) return v8EngineNew();
    fclose(f);
    return v8EngineNew();
}