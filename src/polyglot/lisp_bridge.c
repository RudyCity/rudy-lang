#include "rudy/polyglot/lisp_bridge.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

#define LISP_MAX_ENV 128

typedef struct {
    char name[64];
    Value value;
} LispBinding;

typedef struct {
    LispBinding bindings[LISP_MAX_ENV];
    int count;
} LispEnv;

static LispEnv g_globalLispEnv;
static bool g_lispEnvInited = false;

static void initLispEnv(LispEnv* env) {
    env->count = 0;
}

static LispEnv* getGlobalLispEnv(void) {
    if (!g_lispEnvInited) {
        initLispEnv(&g_globalLispEnv);
        g_lispEnvInited = true;
    }
    return &g_globalLispEnv;
}

static void envSet(LispEnv* env, const char* name, Value val) {
    for (int i = 0; i < env->count; i++) {
        if (strcmp(env->bindings[i].name, name) == 0) {
            env->bindings[i].value = val;
            return;
        }
    }
    if (env->count < LISP_MAX_ENV) {
        strncpy(env->bindings[env->count].name, name, 63);
        env->bindings[env->count].name[63] = '\0';
        env->bindings[env->count].value = val;
        env->count++;
    }
}

static bool envGet(LispEnv* env, const char* name, Value* out) {
    for (int i = 0; i < env->count; i++) {
        if (strcmp(env->bindings[i].name, name) == 0) {
            *out = env->bindings[i].value;
            return true;
        }
    }
    return false;
}

static const char* skipLispWs(const char* p) {
    while (*p && (isspace((unsigned char)*p) || *p == ';')) {
        if (*p == ';') {
            while (*p && *p != '\n') p++;
        } else {
            p++;
        }
    }
    return p;
}

static Value evalLispExpr(LispEnv* env, const char** strPtr);

static Value evalLispList(LispEnv* env, const char** strPtr) {
    const char* p = *strPtr;
    p = skipLispWs(p);
    if (*p == ')') {
        (*strPtr)++;
        return OBJ_VAL(newList());
    }

    // Read operator or special form
    char op[64];
    int oi = 0;
    while (*p && !isspace((unsigned char)*p) && *p != '(' && *p != ')' && oi < 63) {
        op[oi++] = *p++;
    }
    op[oi] = '\0';
    p = skipLispWs(p);

    if (strcmp(op, "+") == 0) {
        double sum = 0.0;
        while (*p && *p != ')') {
            Value v = evalLispExpr(env, &p);
            if (IS_NUMBER(v)) sum += AS_NUMBER(v);
            p = skipLispWs(p);
        }
        if (*p == ')') p++;
        *strPtr = p;
        return NUMBER_VAL(sum);
    } else if (strcmp(op, "-") == 0) {
        Value first = evalLispExpr(env, &p);
        double diff = IS_NUMBER(first) ? AS_NUMBER(first) : 0.0;
        p = skipLispWs(p);
        if (*p == ')') {
            p++;
            *strPtr = p;
            return NUMBER_VAL(-diff);
        }
        while (*p && *p != ')') {
            Value v = evalLispExpr(env, &p);
            if (IS_NUMBER(v)) diff -= AS_NUMBER(v);
            p = skipLispWs(p);
        }
        if (*p == ')') p++;
        *strPtr = p;
        return NUMBER_VAL(diff);
    } else if (strcmp(op, "*") == 0) {
        double prod = 1.0;
        while (*p && *p != ')') {
            Value v = evalLispExpr(env, &p);
            if (IS_NUMBER(v)) prod *= AS_NUMBER(v);
            p = skipLispWs(p);
        }
        if (*p == ')') p++;
        *strPtr = p;
        return NUMBER_VAL(prod);
    } else if (strcmp(op, "/") == 0) {
        Value first = evalLispExpr(env, &p);
        double quotient = IS_NUMBER(first) ? AS_NUMBER(first) : 1.0;
        p = skipLispWs(p);
        while (*p && *p != ')') {
            Value v = evalLispExpr(env, &p);
            if (IS_NUMBER(v) && AS_NUMBER(v) != 0.0) quotient /= AS_NUMBER(v);
            p = skipLispWs(p);
        }
        if (*p == ')') p++;
        *strPtr = p;
        return NUMBER_VAL(quotient);
    } else if (strcmp(op, "define") == 0 || strcmp(op, "def") == 0) {
        char varName[64];
        int vi = 0;
        p = skipLispWs(p);
        while (*p && !isspace((unsigned char)*p) && *p != ')' && vi < 63) {
            varName[vi++] = *p++;
        }
        varName[vi] = '\0';
        p = skipLispWs(p);
        Value val = evalLispExpr(env, &p);
        envSet(env, varName, val);
        p = skipLispWs(p);
        if (*p == ')') p++;
        *strPtr = p;
        return val;
    } else if (strcmp(op, "if") == 0) {
        Value cond = evalLispExpr(env, &p);
        p = skipLispWs(p);
        Value thenVal = evalLispExpr(env, &p);
        p = skipLispWs(p);
        Value elseVal = NIL_VAL;
        if (*p && *p != ')') {
            elseVal = evalLispExpr(env, &p);
        }
        p = skipLispWs(p);
        if (*p == ')') p++;
        *strPtr = p;
        bool isTrue = (IS_BOOL(cond) && AS_BOOL(cond)) || (IS_NUMBER(cond) && AS_NUMBER(cond) != 0.0);
        return isTrue ? thenVal : elseVal;
    } else if (strcmp(op, "list") == 0) {
        ObjList* list = newList();
        push(OBJ_VAL(list));
        while (*p && *p != ')') {
            Value item = evalLispExpr(env, &p);
            listAppend(list, item);
            p = skipLispWs(p);
        }
        if (*p == ')') p++;
        pop();
        *strPtr = p;
        return OBJ_VAL(list);
    } else if (strcmp(op, "car") == 0) {
        Value l = evalLispExpr(env, &p);
        p = skipLispWs(p);
        if (*p == ')') p++;
        *strPtr = p;
        if (IS_LIST(l)) {
            ObjList* list = AS_LIST(l);
            if (list->items.count > 0) return list->items.values[0];
        }
        return NIL_VAL;
    } else if (strcmp(op, "cdr") == 0) {
        Value l = evalLispExpr(env, &p);
        p = skipLispWs(p);
        if (*p == ')') p++;
        *strPtr = p;
        if (IS_LIST(l)) {
            ObjList* list = AS_LIST(l);
            ObjList* res = newList();
            push(OBJ_VAL(res));
            for (int i = 1; i < list->items.count; i++) {
                listAppend(res, list->items.values[i]);
            }
            pop();
            return OBJ_VAL(res);
        }
        return NIL_VAL;
    } else if (strcmp(op, "cons") == 0) {
        Value head = evalLispExpr(env, &p);
        p = skipLispWs(p);
        Value tail = evalLispExpr(env, &p);
        p = skipLispWs(p);
        if (*p == ')') p++;
        *strPtr = p;
        ObjList* res = newList();
        push(OBJ_VAL(res));
        listAppend(res, head);
        if (IS_LIST(tail)) {
            ObjList* tList = AS_LIST(tail);
            for (int i = 0; i < tList->items.count; i++) {
                listAppend(res, tList->items.values[i]);
            }
        } else {
            listAppend(res, tail);
        }
        pop();
        return OBJ_VAL(res);
    }

    // Default fallback: consume until ')'
    while (*p && *p != ')') p++;
    if (*p == ')') p++;
    *strPtr = p;
    return NIL_VAL;
}

static Value evalLispExpr(LispEnv* env, const char** strPtr) {
    const char* p = skipLispWs(*strPtr);
    if (!*p) {
        *strPtr = p;
        return NIL_VAL;
    }

    if (*p == '(') {
        p++;
        *strPtr = p;
        return evalLispList(env, strPtr);
    }

    if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)*(p + 1)))) {
        char* end;
        double val = strtod(p, &end);
        *strPtr = end;
        return NUMBER_VAL(val);
    }

    if (*p == '"') {
        p++;
        const char* start = p;
        while (*p && *p != '"') p++;
        size_t len = (size_t)(p - start);
        if (*p == '"') p++;
        *strPtr = p;
        return OBJ_VAL(copyString(start, (int)len));
    }

    // Symbol identifier
    char sym[64];
    int si = 0;
    while (*p && !isspace((unsigned char)*p) && *p != '(' && *p != ')' && si < 63) {
        sym[si++] = *p++;
    }
    sym[si] = '\0';
    *strPtr = p;

    if (strcmp(sym, "t") == 0 || strcmp(sym, "true") == 0) return TRUE_VAL;
    if (strcmp(sym, "nil") == 0 || strcmp(sym, "false") == 0) return NIL_VAL;

    Value val;
    if (envGet(env, sym, &val)) {
        return val;
    }
    return OBJ_VAL(copyString(sym, si));
}

Value lispIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value lispVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Lisp / Scheme 1.0 (Rudy S-Expression Engine)", 44));
}

Value lispEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* code = AS_CSTRING(args[0]);
    LispEnv* env = getGlobalLispEnv();
    const char* p = code;
    Value result = NIL_VAL;
    while (*p) {
        p = skipLispWs(p);
        if (!*p) break;
        result = evalLispExpr(env, &p);
    }
    return result;
}

Value lispParseNative(int argCount, Value* args) {
    return lispEvalNative(argCount, args);
}

Value lispToSExprNative(int argCount, Value* args) {
    if (argCount < 1) return OBJ_VAL(copyString("()", 2));
    if (IS_NUMBER(args[0])) {
        char buf[64];
        snprintf(buf, sizeof(buf), "%.14g", AS_NUMBER(args[0]));
        return OBJ_VAL(copyString(buf, (int)strlen(buf)));
    } else if (IS_STRING(args[0])) {
        return args[0];
    } else if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        char buf[512] = "(";
        for (int i = 0; i < list->items.count; i++) {
            if (i > 0) strcat(buf, " ");
            if (IS_NUMBER(list->items.values[i])) {
                char nb[32];
                snprintf(nb, sizeof(nb), "%.14g", AS_NUMBER(list->items.values[i]));
                strcat(buf, nb);
            }
        }
        strcat(buf, ")");
        return OBJ_VAL(copyString(buf, (int)strlen(buf)));
    }
    return OBJ_VAL(copyString("nil", 3));
}

Value lispDefineNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0])) {
        return FALSE_VAL;
    }
    const char* name = AS_CSTRING(args[0]);
    LispEnv* env = getGlobalLispEnv();
    envSet(env, name, args[1]);
    return TRUE_VAL;
}
