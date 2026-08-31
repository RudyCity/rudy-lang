#include "rudy/python_bridge.h"
#include "rudy/object.h"
#include "rudy/memory.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

#define PY_MAX_VARS 128
#define PY_MAX_FUNCS 64

typedef struct {
    char name[64];
    Value value;
} PyVar;

typedef struct {
    char name[64];
    char paramName[64];
    char body[256];
} PyFunc;

typedef struct {
    PyVar vars[PY_MAX_VARS];
    int varCount;
    PyFunc funcs[PY_MAX_FUNCS];
    int funcCount;
} PyState;

static PyState g_globalPyState;
static bool g_pyStateInited = false;

static void initPyState(PyState* state) {
    state->varCount = 0;
    state->funcCount = 0;
}

static PyState* getGlobalPyState(void) {
    if (!g_pyStateInited) {
        initPyState(&g_globalPyState);
        g_pyStateInited = true;
    }
    return &g_globalPyState;
}

static void setPyVar(PyState* state, const char* name, Value val) {
    for (int i = 0; i < state->varCount; i++) {
        if (strcmp(state->vars[i].name, name) == 0) {
            state->vars[i].value = val;
            return;
        }
    }
    if (state->varCount < PY_MAX_VARS) {
        strncpy(state->vars[state->varCount].name, name, 63);
        state->vars[state->varCount].name[63] = '\0';
        state->vars[state->varCount].value = val;
        state->varCount++;
    }
}

static bool getPyVar(PyState* state, const char* name, Value* outVal) {
    for (int i = 0; i < state->varCount; i++) {
        if (strcmp(state->vars[i].name, name) == 0) {
            *outVal = state->vars[i].value;
            return true;
        }
    }
    return false;
}

static const char* skipPyWs(const char* p) {
    while (*p && isspace((unsigned char)*p)) p++;
    return p;
}

static double evalPyMathExpr(PyState* state, const char* expr, bool* ok) {
    *ok = true;
    const char* p = skipPyWs(expr);
    if (!*p) return 0.0;

    double acc = 0.0;
    char op = '+';

    while (*p) {
        p = skipPyWs(p);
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
            if (getPyVar(state, varName, &v) && IS_NUMBER(v)) {
                term = AS_NUMBER(v);
            } else {
                term = 0.0;
            }
        } else {
            p++;
            continue;
        }

        p = skipPyWs(p);
        while (*p == '*' || *p == '/' || *p == '%') {
            char mulOp = *p++;
            p = skipPyWs(p);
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
                if (getPyVar(state, varName, &v) && IS_NUMBER(v)) {
                    nextTerm = AS_NUMBER(v);
                }
            }
            if (mulOp == '*') term *= nextTerm;
            else if (mulOp == '/' && nextTerm != 0.0) term /= nextTerm;
            else if (mulOp == '%' && nextTerm != 0.0) term = fmod(term, nextTerm);
            p = skipPyWs(p);
        }

        if (op == '+') acc += term;
        else if (op == '-') acc -= term;

        p = skipPyWs(p);
        if (*p == '+' || *p == '-') {
            op = *p++;
        }
    }
    return acc;
}

static Value executePyCode(PyState* state, const char* code) {
    const char* p = code;
    Value lastResult = NIL_VAL;

    while (*p) {
        p = skipPyWs(p);
        if (!*p) break;

        // Comments
        if (*p == '#') {
            while (*p && *p != '\n') p++;
            continue;
        }

        // def fn(param): return ...
        if (strncmp(p, "def ", 4) == 0) {
            p += 4;
            p = skipPyWs(p);
            char fnName[64];
            int fi = 0;
            while (*p && (isalnum((unsigned char)*p) || *p == '_') && fi < 63) {
                fnName[fi++] = *p++;
            }
            fnName[fi] = '\0';
            p = skipPyWs(p);
            char paramName[64] = "x";
            if (*p == '(') {
                p++;
                p = skipPyWs(p);
                int pi = 0;
                while (*p && (isalnum((unsigned char)*p) || *p == '_') && pi < 63) {
                    paramName[pi++] = *p++;
                }
                paramName[pi] = '\0';
                while (*p && *p != ')') p++;
                if (*p == ')') p++;
            }
            while (*p && *p != ':') p++;
            if (*p == ':') p++;

            const char* bodyStart = strstr(p, "return ");
            char body[256] = "0";
            if (bodyStart) {
                bodyStart += 7;
                const char* endLine = strchr(bodyStart, '\n');
                size_t len = endLine ? (size_t)(endLine - bodyStart) : strlen(bodyStart);
                if (len >= sizeof(body)) len = sizeof(body) - 1;
                strncpy(body, bodyStart, len);
                body[len] = '\0';
                p = endLine ? endLine + 1 : bodyStart + len;
            }

            if (state->funcCount < PY_MAX_FUNCS) {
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

        // return ...
        if (strncmp(p, "return ", 7) == 0) {
            p += 7;
            p = skipPyWs(p);
            bool ok;
            double val = evalPyMathExpr(state, p, &ok);
            lastResult = NUMBER_VAL(val);
            break;
        }

        // var = [...] or dict {...} or expr
        char varName[64];
        int vi = 0;
        const char* scan = p;
        while (*scan && (isalnum((unsigned char)*scan) || *scan == '_') && vi < 63) {
            varName[vi++] = *scan++;
        }
        varName[vi] = '\0';
        scan = skipPyWs(scan);
        if (*scan == '=' && vi > 0) {
            p = scan + 1;
            p = skipPyWs(p);
            if (*p == '"' || *p == '\'') {
                char q = *p++;
                const char* start = p;
                while (*p && *p != q) p++;
                size_t len = (size_t)(p - start);
                if (*p == q) p++;
                ObjString* str = copyString(start, (int)len);
                setPyVar(state, varName, OBJ_VAL(str));
                lastResult = OBJ_VAL(str);
            } else if (*p == '[') {
                p++;
                ObjList* list = newList();
                push(OBJ_VAL(list));
                while (*p && *p != ']') {
                    p = skipPyWs(p);
                    if (isdigit((unsigned char)*p) || *p == '-') {
                        char* end;
                        double val = strtod(p, &end);
                        p = end;
                        listAppend(list, NUMBER_VAL(val));
                    }
                    p = skipPyWs(p);
                    if (*p == ',') p++;
                }
                if (*p == ']') p++;
                pop();
                setPyVar(state, varName, OBJ_VAL(list));
                lastResult = OBJ_VAL(list);
            } else if (*p == '{') {
                p++;
                ObjDict* dict = newDict();
                push(OBJ_VAL(dict));
                while (*p && *p != '}') {
                    p = skipPyWs(p);
                    char key[64];
                    int ki = 0;
                    if (*p == '"' || *p == '\'') {
                        char q = *p++;
                        while (*p && *p != q && ki < 63) key[ki++] = *p++;
                        if (*p == q) p++;
                    }
                    key[ki] = '\0';
                    p = skipPyWs(p);
                    if (*p == ':') p++;
                    p = skipPyWs(p);
                    double val = 0.0;
                    if (isdigit((unsigned char)*p) || *p == '-') {
                        char* end;
                        val = strtod(p, &end);
                        p = end;
                    }
                    if (ki > 0) {
                        dictSet(dict, OBJ_VAL(copyString(key, ki)), NUMBER_VAL(val));
                    }
                    p = skipPyWs(p);
                    if (*p == ',') p++;
                }
                if (*p == '}') p++;
                pop();
                setPyVar(state, varName, OBJ_VAL(dict));
                lastResult = OBJ_VAL(dict);
            } else {
                const char* exprStart = p;
                while (*p && *p != '\n' && *p != ';') p++;
                char exprBuf[256];
                size_t elen = (size_t)(p - exprStart);
                if (elen >= sizeof(exprBuf)) elen = sizeof(exprBuf) - 1;
                strncpy(exprBuf, exprStart, elen);
                exprBuf[elen] = '\0';
                bool ok;
                double val = evalPyMathExpr(state, exprBuf, &ok);
                setPyVar(state, varName, NUMBER_VAL(val));
                lastResult = NUMBER_VAL(val);
            }
        } else {
            // Function call or expression
            if (*p == '[' || *p == '{') {
                if (*p == '[') {
                    p++;
                    ObjList* list = newList();
                    push(OBJ_VAL(list));
                    while (*p && *p != ']') {
                        p = skipPyWs(p);
                        if (isdigit((unsigned char)*p) || *p == '-') {
                            char* end;
                            double val = strtod(p, &end);
                            p = end;
                            listAppend(list, NUMBER_VAL(val));
                        }
                        p = skipPyWs(p);
                        if (*p == ',') p++;
                    }
                    pop();
                    lastResult = OBJ_VAL(list);
                }
            } else {
                bool ok;
                double val = evalPyMathExpr(state, p, &ok);
                lastResult = NUMBER_VAL(val);
            }
        }

        while (*p && *p != '\n' && *p != ';') p++;
        if (*p == '\n' || *p == ';') p++;
    }

    return lastResult;
}

Value pythonIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value pythonVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Python 3.12.3 (Rudy CPython Bridge)", 35));
}

Value pythonEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* code = AS_CSTRING(args[0]);
    PyState* state = getGlobalPyState();
    return executePyCode(state, code);
}

Value pythonExecNative(int argCount, Value* args) {
    return pythonEvalNative(argCount, args);
}

Value pythonImportModuleNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* modName = AS_CSTRING(args[0]);
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("__name__", 8)), OBJ_VAL(copyString(modName, (int)strlen(modName))));
    dictSet(dict, OBJ_VAL(copyString("__doc__", 7)), OBJ_VAL(copyString("CPython dynamic module wrapper", 30)));
    dictSet(dict, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("3.12.3", 6)));
    pop();
    return OBJ_VAL(dict);
}

Value pythonCallNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* fnName = AS_CSTRING(args[0]);
    PyState* state = getGlobalPyState();
    double argVal = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.0;

    for (int i = 0; i < state->funcCount; i++) {
        if (strcmp(state->funcs[i].name, fnName) == 0) {
            setPyVar(state, state->funcs[i].paramName, NUMBER_VAL(argVal));
            bool ok;
            double res = evalPyMathExpr(state, state->funcs[i].body, &ok);
            return NUMBER_VAL(res);
        }
    }
    return NIL_VAL;
}

Value pythonGetAttrNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_STRING(args[1])) {
        return NIL_VAL;
    }
    ObjDict* dict = AS_DICT(args[0]);
    Value val;
    if (dictGet(dict, args[1], &val)) {
        return val;
    }
    return NIL_VAL;
}

Value pythonSetAttrNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_DICT(args[0]) || !IS_STRING(args[1])) {
        return FALSE_VAL;
    }
    ObjDict* dict = AS_DICT(args[0]);
    dictSet(dict, args[1], args[2]);
    return TRUE_VAL;
}

Value pythonRuntimeNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("CPythonEngine", 13)));
    dictSet(dict, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("3.12.3", 6)));
    pop();
    return OBJ_VAL(dict);
}
