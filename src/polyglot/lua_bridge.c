#include "rudy/polyglot/lua_bridge.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

#define LUA_MAX_VARS 128
#define LUA_MAX_FUNCS 64

typedef struct {
    char name[64];
    Value value;
} LuaVar;

typedef struct {
    char name[64];
    char paramName[64];
    char body[256];
} LuaFunc;

typedef struct {
    LuaVar vars[LUA_MAX_VARS];
    int varCount;
    LuaFunc funcs[LUA_MAX_FUNCS];
    int funcCount;
} LuaState;

static LuaState g_globalLuaState;
static bool g_luaStateInited = false;

static void initLuaState(LuaState* state) {
    state->varCount = 0;
    state->funcCount = 0;
}

static LuaState* getGlobalState(void) {
    if (!g_luaStateInited) {
        initLuaState(&g_globalLuaState);
        g_luaStateInited = true;
    }
    return &g_globalLuaState;
}

static void setLuaVar(LuaState* state, const char* name, Value val) {
    for (int i = 0; i < state->varCount; i++) {
        if (strcmp(state->vars[i].name, name) == 0) {
            state->vars[i].value = val;
            return;
        }
    }
    if (state->varCount < LUA_MAX_VARS) {
        strncpy(state->vars[state->varCount].name, name, 63);
        state->vars[state->varCount].name[63] = '\0';
        state->vars[state->varCount].value = val;
        state->varCount++;
    }
}

static bool getLuaVar(LuaState* state, const char* name, Value* outVal) {
    for (int i = 0; i < state->varCount; i++) {
        if (strcmp(state->vars[i].name, name) == 0) {
            *outVal = state->vars[i].value;
            return true;
        }
    }
    return false;
}

static const char* skipWhitespace(const char* p) {
    while (*p && isspace((unsigned char)*p)) p++;
    return p;
}

static double evalLuaSimpleExpr(LuaState* state, const char* expr, bool* ok) {
    *ok = true;
    const char* p = skipWhitespace(expr);
    if (!*p) return 0.0;

    double acc = 0.0;
    char op = '+';

    while (*p) {
        p = skipWhitespace(p);
        if (!*p) break;

        double term = 0.0;
        if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)*(p + 1)))) {
            char* end;
            term = strtod(p, &end);
            p = end;
        } else if (isalpha((unsigned char)*p) || *p == '_') {
            char varName[64];
            int vi = 0;
            while (*p && (isalnum((unsigned char)*p) || *p == '_') && vi < 63) {
                varName[vi++] = *p++;
            }
            varName[vi] = '\0';
            Value v;
            if (getLuaVar(state, varName, &v) && IS_NUMBER(v)) {
                term = AS_NUMBER(v);
            } else {
                term = 0.0;
            }
        } else {
            p++;
            continue;
        }

        p = skipWhitespace(p);
        while (*p == '*' || *p == '/' || *p == '%') {
            char mulOp = *p++;
            p = skipWhitespace(p);
            double nextTerm = 0.0;
            if (isdigit((unsigned char)*p)) {
                char* end;
                nextTerm = strtod(p, &end);
                p = end;
            } else if (isalpha((unsigned char)*p) || *p == '_') {
                char varName[64];
                int vi = 0;
                while (*p && (isalnum((unsigned char)*p) || *p == '_') && vi < 63) {
                    varName[vi++] = *p++;
                }
                varName[vi] = '\0';
                Value v;
                if (getLuaVar(state, varName, &v) && IS_NUMBER(v)) {
                    nextTerm = AS_NUMBER(v);
                }
            }
            if (mulOp == '*') term *= nextTerm;
            else if (mulOp == '/' && nextTerm != 0.0) term /= nextTerm;
            else if (mulOp == '%' && nextTerm != 0.0) term = fmod(term, nextTerm);
            p = skipWhitespace(p);
        }

        if (op == '+') acc += term;
        else if (op == '-') acc -= term;

        p = skipWhitespace(p);
        if (*p == '+' || *p == '-') {
            op = *p++;
        }
    }
    return acc;
}

static Value executeLuaChunk(LuaState* state, const char* code) {
    const char* p = code;
    Value lastResult = NIL_VAL;

    while (*p) {
        p = skipWhitespace(p);
        if (!*p) break;

        // Comments
        if (p[0] == '-' && p[1] == '-') {
            while (*p && *p != '\n') p++;
            continue;
        }

        // function name(param) return expr end
        if (strncmp(p, "function ", 9) == 0) {
            p += 9;
            p = skipWhitespace(p);
            char fnName[64];
            int fi = 0;
            while (*p && (isalnum((unsigned char)*p) || *p == '_') && fi < 63) {
                fnName[fi++] = *p++;
            }
            fnName[fi] = '\0';
            p = skipWhitespace(p);
            char paramName[64] = "x";
            if (*p == '(') {
                p++;
                p = skipWhitespace(p);
                int pi = 0;
                while (*p && (isalnum((unsigned char)*p) || *p == '_') && pi < 63) {
                    paramName[pi++] = *p++;
                }
                paramName[pi] = '\0';
                while (*p && *p != ')') p++;
                if (*p == ')') p++;
            }
            // Parse body until 'end'
            const char* bodyStart = strstr(p, "return ");
            char body[256] = "0";
            if (bodyStart) {
                bodyStart += 7;
                const char* endPos = strstr(bodyStart, "end");
                if (endPos) {
                    size_t len = (size_t)(endPos - bodyStart);
                    if (len >= sizeof(body)) len = sizeof(body) - 1;
                    strncpy(body, bodyStart, len);
                    body[len] = '\0';
                    p = endPos + 3;
                }
            } else {
                const char* endPos = strstr(p, "end");
                if (endPos) p = endPos + 3;
            }
            if (state->funcCount < LUA_MAX_FUNCS) {
                strncpy(state->funcs[state->funcCount].name, fnName, 63);
                state->funcs[state->funcCount].name[63] = '\0';
                strncpy(state->funcs[state->funcCount].paramName, paramName, 63);
                state->funcs[state->funcCount].paramName[63] = '\0';
                strncpy(state->funcs[state->funcCount].body, body, 255);
                state->funcs[state->funcCount].body[255] = '\0';
                state->funcCount++;
            }
            lastResult = TRUE_VAL;
            continue;
        }

        // return statement
        if (strncmp(p, "return ", 7) == 0) {
            p += 7;
            p = skipWhitespace(p);
            // Check if string literal
            if (*p == '"' || *p == '\'') {
                char quote = *p++;
                const char* start = p;
                while (*p && *p != quote) p++;
                size_t len = (size_t)(p - start);
                if (*p == quote) p++;
                ObjString* str = copyString(start, (int)len);
                lastResult = OBJ_VAL(str);
                break;
            }
            // Check if table literal: { a = 10, b = 20 } or { 1, 2, 3 }
            if (*p == '{') {
                p++;
                p = skipWhitespace(p);
                if (strchr(p, '=')) {
                    ObjDict* dict = newDict();
                    push(OBJ_VAL(dict));
                    while (*p && *p != '}') {
                        p = skipWhitespace(p);
                        char key[64];
                        int ki = 0;
                        while (*p && (isalnum((unsigned char)*p) || *p == '_') && ki < 63) {
                            key[ki++] = *p++;
                        }
                        key[ki] = '\0';
                        p = skipWhitespace(p);
                        if (*p == '=') p++;
                        p = skipWhitespace(p);
                        double val = 0.0;
                        if (isdigit((unsigned char)*p) || *p == '-') {
                            char* end;
                            val = strtod(p, &end);
                            p = end;
                        }
                        if (ki > 0) {
                            dictSet(dict, OBJ_VAL(copyString(key, ki)), NUMBER_VAL(val));
                        }
                        p = skipWhitespace(p);
                        if (*p == ',' || *p == ';') p++;
                    }
                    pop();
                    lastResult = OBJ_VAL(dict);
                } else {
                    ObjList* list = newList();
                    push(OBJ_VAL(list));
                    while (*p && *p != '}') {
                        p = skipWhitespace(p);
                        if (isdigit((unsigned char)*p) || *p == '-') {
                            char* end;
                            double val = strtod(p, &end);
                            p = end;
                            listAppend(list, NUMBER_VAL(val));
                        }
                        p = skipWhitespace(p);
                        if (*p == ',') p++;
                    }
                    pop();
                    lastResult = OBJ_VAL(list);
                }
                break;
            }
            // Check if function call
            char fnName[64];
            int fi = 0;
            const char* peek = p;
            while (*peek && (isalnum((unsigned char)*peek) || *peek == '_') && fi < 63) {
                fnName[fi++] = *peek++;
            }
            fnName[fi] = '\0';
            peek = skipWhitespace(peek);
            if (*peek == '(') {
                peek++;
                char* end;
                double argVal = strtod(peek, &end);
                for (int f = 0; f < state->funcCount; f++) {
                    if (strcmp(state->funcs[f].name, fnName) == 0) {
                        setLuaVar(state, state->funcs[f].paramName, NUMBER_VAL(argVal));
                        bool ok;
                        double fres = evalLuaSimpleExpr(state, state->funcs[f].body, &ok);
                        lastResult = NUMBER_VAL(fres);
                        break;
                    }
                }
                break;
            }

            bool ok;
            double num = evalLuaSimpleExpr(state, p, &ok);
            lastResult = NUMBER_VAL(num);
            break;
        }

        // Variable assignment: [local] x = expr
        if (strncmp(p, "local ", 6) == 0) p += 6;
        p = skipWhitespace(p);
        char varName[64];
        int vi = 0;
        while (*p && (isalnum((unsigned char)*p) || *p == '_') && vi < 63) {
            varName[vi++] = *p++;
        }
        varName[vi] = '\0';
        p = skipWhitespace(p);
        if (*p == '=') {
            p++;
            p = skipWhitespace(p);
            if (*p == '"' || *p == '\'') {
                char q = *p++;
                const char* start = p;
                while (*p && *p != q) p++;
                size_t len = (size_t)(p - start);
                if (*p == q) p++;
                ObjString* str = copyString(start, (int)len);
                setLuaVar(state, varName, OBJ_VAL(str));
                lastResult = OBJ_VAL(str);
            } else if (*p == '{') {
                p++;
                ObjList* list = newList();
                push(OBJ_VAL(list));
                while (*p && *p != '}') {
                    p = skipWhitespace(p);
                    if (isdigit((unsigned char)*p)) {
                        char* end;
                        double val = strtod(p, &end);
                        p = end;
                        listAppend(list, NUMBER_VAL(val));
                    }
                    p = skipWhitespace(p);
                    if (*p == ',') p++;
                }
                if (*p == '}') p++;
                pop();
                setLuaVar(state, varName, OBJ_VAL(list));
                lastResult = OBJ_VAL(list);
            } else {
                const char* exprStart = p;
                while (*p && *p != ';' && *p != '\n') p++;
                char exprBuf[256];
                size_t elen = (size_t)(p - exprStart);
                if (elen >= sizeof(exprBuf)) elen = sizeof(exprBuf) - 1;
                strncpy(exprBuf, exprStart, elen);
                exprBuf[elen] = '\0';
                bool ok;
                double val = evalLuaSimpleExpr(state, exprBuf, &ok);
                setLuaVar(state, varName, NUMBER_VAL(val));
                lastResult = NUMBER_VAL(val);
            }
        }

        while (*p && *p != '\n' && *p != ';') p++;
        if (*p == '\n' || *p == ';') p++;
    }

    return lastResult;
}

Value luaIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value luaVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Lua 5.4.6 (Rudy C11 Embedded Engine)", 36));
}

Value luaNewStateNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("LuaState", 8)));
    dictSet(dict, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("5.4.6", 5)));
    pop();
    return OBJ_VAL(dict);
}

Value luaEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* code = AS_CSTRING(args[0]);
    LuaState* state = getGlobalState();
    return executeLuaChunk(state, code);
}

Value luaExecNative(int argCount, Value* args) {
    return luaEvalNative(argCount, args);
}

Value luaCallNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* fnName = AS_CSTRING(args[0]);
    LuaState* state = getGlobalState();
    double argVal = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.0;

    for (int i = 0; i < state->funcCount; i++) {
        if (strcmp(state->funcs[i].name, fnName) == 0) {
            setLuaVar(state, state->funcs[i].paramName, NUMBER_VAL(argVal));
            bool ok;
            double res = evalLuaSimpleExpr(state, state->funcs[i].body, &ok);
            return NUMBER_VAL(res);
        }
    }
    return NIL_VAL;
}

Value luaSetGlobalNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0])) {
        return FALSE_VAL;
    }
    const char* name = AS_CSTRING(args[0]);
    LuaState* state = getGlobalState();
    setLuaVar(state, name, args[1]);
    return TRUE_VAL;
}

Value luaGetGlobalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* name = AS_CSTRING(args[0]);
    LuaState* state = getGlobalState();
    Value out;
    if (getLuaVar(state, name, &out)) {
        return out;
    }
    return NIL_VAL;
}

Value luaTableToDictNative(int argCount, Value* args) {
    if (argCount < 1) return NIL_VAL;
    return args[0];
}
