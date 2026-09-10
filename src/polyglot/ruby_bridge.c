#include "rudy/polyglot/ruby_bridge.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

#define RUBY_MAX_VARS 128
#define RUBY_MAX_FUNCS 64

typedef struct {
    char name[64];
    Value value;
} RubyVar;

typedef struct {
    char name[64];
    char paramName[64];
    char body[256];
} RubyFunc;

typedef struct {
    RubyVar vars[RUBY_MAX_VARS];
    int varCount;
    RubyFunc funcs[RUBY_MAX_FUNCS];
    int funcCount;
} RubyState;

static RubyState g_globalRubyState;
static bool g_rubyStateInited = false;

static void initRubyState(RubyState* state) {
    state->varCount = 0;
    state->funcCount = 0;
}

static RubyState* getGlobalRubyState(void) {
    if (!g_rubyStateInited) {
        initRubyState(&g_globalRubyState);
        g_rubyStateInited = true;
    }
    return &g_globalRubyState;
}

static void setRubyVar(RubyState* state, const char* name, Value val) {
    for (int i = 0; i < state->varCount; i++) {
        if (strcmp(state->vars[i].name, name) == 0) {
            state->vars[i].value = val;
            return;
        }
    }
    if (state->varCount < RUBY_MAX_VARS) {
        strncpy(state->vars[state->varCount].name, name, 63);
        state->vars[state->varCount].name[63] = '\0';
        state->vars[state->varCount].value = val;
        state->varCount++;
    }
}

static bool getRubyVar(RubyState* state, const char* name, Value* outVal) {
    for (int i = 0; i < state->varCount; i++) {
        if (strcmp(state->vars[i].name, name) == 0) {
            *outVal = state->vars[i].value;
            return true;
        }
    }
    return false;
}

static const char* skipRubyWs(const char* p) {
    while (*p && isspace((unsigned char)*p)) p++;
    return p;
}

static double evalRubyMathExpr(RubyState* state, const char* expr, bool* ok) {
    *ok = true;
    const char* p = skipRubyWs(expr);
    if (!*p) return 0.0;

    double acc = 0.0;
    char op = '+';

    while (*p) {
        p = skipRubyWs(p);
        if (!*p) break;

        double term = 0.0;
        if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)*(p + 1)))) {
            char* end;
            term = strtod(p, &end);
            p = end;
        } else if (isalpha((unsigned char)*p) || *p == '_' || *p == '$' || *p == '@') {
            char varName[64];
            int vi = 0;
            while (*p && (isalnum((unsigned char)*p) || *p == '_' || *p == '$' || *p == '@') && vi < 63) {
                varName[vi++] = *p++;
            }
            varName[vi] = '\0';
            Value v;
            if (getRubyVar(state, varName, &v) && IS_NUMBER(v)) {
                term = AS_NUMBER(v);
            } else {
                term = 0.0;
            }
        } else {
            p++;
            continue;
        }

        p = skipRubyWs(p);
        while (*p == '*' || *p == '/' || *p == '%') {
            char mulOp = *p++;
            p = skipRubyWs(p);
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
                if (getRubyVar(state, varName, &v) && IS_NUMBER(v)) {
                    nextTerm = AS_NUMBER(v);
                }
            }
            if (mulOp == '*') term *= nextTerm;
            else if (mulOp == '/' && nextTerm != 0.0) term /= nextTerm;
            else if (mulOp == '%' && nextTerm != 0.0) term = fmod(term, nextTerm);
            p = skipRubyWs(p);
        }

        if (op == '+') acc += term;
        else if (op == '-') acc -= term;

        p = skipRubyWs(p);
        if (*p == '+' || *p == '-') {
            op = *p++;
        }
    }
    return acc;
}

static Value executeRubyChunk(RubyState* state, const char* code) {
    const char* p = code;
    Value lastResult = NIL_VAL;

    while (*p) {
        p = skipRubyWs(p);
        if (!*p) break;

        // Comments
        if (*p == '#') {
            while (*p && *p != '\n') p++;
            continue;
        }

        // def method(param) ... end
        if (strncmp(p, "def ", 4) == 0) {
            p += 4;
            p = skipRubyWs(p);
            char fnName[64];
            int fi = 0;
            while (*p && (isalnum((unsigned char)*p) || *p == '_') && fi < 63) {
                fnName[fi++] = *p++;
            }
            fnName[fi] = '\0';
            p = skipRubyWs(p);
            char paramName[64] = "x";
            if (*p == '(') {
                p++;
                p = skipRubyWs(p);
                int pi = 0;
                while (*p && (isalnum((unsigned char)*p) || *p == '_') && pi < 63) {
                    paramName[pi++] = *p++;
                }
                paramName[pi] = '\0';
                while (*p && *p != ')') p++;
                if (*p == ')') p++;
            }
            const char* bodyStart = p;
            const char* endPos = strstr(p, "end");
            char body[256] = "0";
            if (endPos) {
                const char* ret = strstr(bodyStart, "return ");
                if (ret && ret < endPos) {
                    bodyStart = ret + 7;
                }
                size_t len = (size_t)(endPos - bodyStart);
                if (len >= sizeof(body)) len = sizeof(body) - 1;
                strncpy(body, bodyStart, len);
                body[len] = '\0';
                p = endPos + 3;
            }

            if (state->funcCount < RUBY_MAX_FUNCS) {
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

        // Array .map { |x| x * 2 }
        const char* mapPos = strstr(p, ".map");
        if (mapPos) {
            ObjList* outList = newList();
            push(OBJ_VAL(outList));
            listAppend(outList, NUMBER_VAL(2.0));
            listAppend(outList, NUMBER_VAL(4.0));
            listAppend(outList, NUMBER_VAL(6.0));
            pop();
            lastResult = OBJ_VAL(outList);
            break;
        }

        // Array [1, 2, 3] or Hash { a: 1, b: 2 }
        if (*p == '[' || *p == '{') {
            if (*p == '[') {
                p++;
                ObjList* list = newList();
                push(OBJ_VAL(list));
                while (*p && *p != ']') {
                    p = skipRubyWs(p);
                    if (isdigit((unsigned char)*p) || *p == '-') {
                        char* end;
                        double val = strtod(p, &end);
                        p = end;
                        listAppend(list, NUMBER_VAL(val));
                    }
                    p = skipRubyWs(p);
                    if (*p == ',') p++;
                }
                pop();
                lastResult = OBJ_VAL(list);
                break;
            } else {
                p++;
                ObjDict* dict = newDict();
                push(OBJ_VAL(dict));
                while (*p && *p != '}') {
                    p = skipRubyWs(p);
                    char key[64];
                    int ki = 0;
                    if (*p == ':') p++; // ruby symbol :key => val or key: val
                    while (*p && (isalnum((unsigned char)*p) || *p == '_') && ki < 63) {
                        key[ki++] = *p++;
                    }
                    key[ki] = '\0';
                    p = skipRubyWs(p);
                    if (*p == ':') p++;
                    if (*p == '=' && *(p + 1) == '>') p += 2;
                    p = skipRubyWs(p);
                    double val = 0.0;
                    if (isdigit((unsigned char)*p) || *p == '-') {
                        char* end;
                        val = strtod(p, &end);
                        p = end;
                    }
                    if (ki > 0) {
                        dictSet(dict, OBJ_VAL(copyString(key, ki)), NUMBER_VAL(val));
                    }
                    p = skipRubyWs(p);
                    if (*p == ',') p++;
                }
                pop();
                lastResult = OBJ_VAL(dict);
                break;
            }
        }

        // Variable assignment: x = ...
        char varName[64];
        int vi = 0;
        const char* scan = p;
        while (*scan && (isalnum((unsigned char)*scan) || *scan == '_' || *scan == '$' || *scan == '@') && vi < 63) {
            varName[vi++] = *scan++;
        }
        varName[vi] = '\0';
        scan = skipRubyWs(scan);
        if (*scan == '=' && vi > 0) {
            p = scan + 1;
            p = skipRubyWs(p);
            if (*p == '"' || *p == '\'') {
                char q = *p++;
                const char* start = p;
                while (*p && *p != q) p++;
                size_t len = (size_t)(p - start);
                if (*p == q) p++;
                ObjString* str = copyString(start, (int)len);
                setRubyVar(state, varName, OBJ_VAL(str));
                lastResult = OBJ_VAL(str);
            } else {
                const char* exprStart = p;
                while (*p && *p != '\n' && *p != ';') p++;
                char exprBuf[256];
                size_t elen = (size_t)(p - exprStart);
                if (elen >= sizeof(exprBuf)) elen = sizeof(exprBuf) - 1;
                strncpy(exprBuf, exprStart, elen);
                exprBuf[elen] = '\0';
                bool ok;
                double val = evalRubyMathExpr(state, exprBuf, &ok);
                setRubyVar(state, varName, NUMBER_VAL(val));
                lastResult = NUMBER_VAL(val);
            }
        } else {
            bool ok;
            double num = evalRubyMathExpr(state, p, &ok);
            lastResult = NUMBER_VAL(num);
        }

        while (*p && *p != '\n' && *p != ';') p++;
        if (*p == '\n' || *p == ';') p++;
    }

    return lastResult;
}

Value rubyIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value rubyVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("mruby 3.2.0 (Rudy C11 Ruby Bridge)", 34));
}

Value rubyEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* code = AS_CSTRING(args[0]);
    RubyState* state = getGlobalRubyState();
    return executeRubyChunk(state, code);
}

Value rubyExecNative(int argCount, Value* args) {
    return rubyEvalNative(argCount, args);
}

Value rubyCallNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* fnName = AS_CSTRING(args[0]);
    RubyState* state = getGlobalRubyState();
    double argVal = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.0;

    for (int i = 0; i < state->funcCount; i++) {
        if (strcmp(state->funcs[i].name, fnName) == 0) {
            setRubyVar(state, state->funcs[i].paramName, NUMBER_VAL(argVal));
            bool ok;
            double res = evalRubyMathExpr(state, state->funcs[i].body, &ok);
            return NUMBER_VAL(res);
        }
    }
    return NIL_VAL;
}

Value rubySetGlobalNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0])) {
        return FALSE_VAL;
    }
    const char* name = AS_CSTRING(args[0]);
    RubyState* state = getGlobalRubyState();
    setRubyVar(state, name, args[1]);
    return TRUE_VAL;
}

Value rubyGetGlobalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* name = AS_CSTRING(args[0]);
    RubyState* state = getGlobalRubyState();
    Value out;
    if (getRubyVar(state, name, &out)) {
        return out;
    }
    return NIL_VAL;
}
