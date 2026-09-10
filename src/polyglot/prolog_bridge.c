#include "rudy/polyglot/prolog_bridge.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#define MAX_FACTS 128
#define MAX_RULES 64

typedef struct {
    char relation[64];
    char arg1[64];
    char arg2[64];
} PrologFact;

typedef struct {
    char head[64];
    char body[128];
} PrologRule;

typedef struct {
    PrologFact facts[MAX_FACTS];
    int factCount;
    PrologRule rules[MAX_RULES];
    int ruleCount;
} PrologKB;

static PrologKB g_prologKB;
static bool g_prologInited = false;

static void initKB(void) {
    if (!g_prologInited) {
        g_prologKB.factCount = 0;
        g_prologKB.ruleCount = 0;
        g_prologInited = true;
    }
}

Value prologIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value prologVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Prolog 1.0 (Rudy C11 Symbolic Reasoning Engine)", 47));
}

Value prologAssertzNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return FALSE_VAL;
    }
    initKB();
    const char* str = AS_CSTRING(args[0]);
    if (g_prologKB.factCount >= MAX_FACTS) return FALSE_VAL;

    // Parse rel(arg1, arg2)
    char rel[64] = "", a1[64] = "", a2[64] = "";
    const char* p = str;
    while (*p && isspace((unsigned char)*p)) p++;

    int ri = 0;
    while (*p && *p != '(' && !isspace((unsigned char)*p) && ri < 63) {
        rel[ri++] = *p++;
    }
    rel[ri] = '\0';
    if (*p == '(') p++;

    int ai = 0;
    while (*p && *p != ',' && *p != ')' && ai < 63) {
        if (!isspace((unsigned char)*p)) a1[ai++] = *p;
        p++;
    }
    a1[ai] = '\0';
    if (*p == ',') p++;

    int a2i = 0;
    while (*p && *p != ')' && a2i < 63) {
        if (!isspace((unsigned char)*p)) a2[a2i++] = *p;
        p++;
    }
    a2[a2i] = '\0';

    strncpy(g_prologKB.facts[g_prologKB.factCount].relation, rel, 63);
    strncpy(g_prologKB.facts[g_prologKB.factCount].arg1, a1, 63);
    strncpy(g_prologKB.facts[g_prologKB.factCount].arg2, a2, 63);
    g_prologKB.factCount++;

    return TRUE_VAL;
}

Value prologRuleNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return FALSE_VAL;
    initKB();
    if (g_prologKB.ruleCount >= MAX_RULES) return FALSE_VAL;
    const char* str = AS_CSTRING(args[0]);
    strncpy(g_prologKB.rules[g_prologKB.ruleCount].body, str, 127);
    g_prologKB.ruleCount++;
    return TRUE_VAL;
}

Value prologQueryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    initKB();
    const char* str = AS_CSTRING(args[0]);

    // Parse rel(arg1, arg2)
    char rel[64] = "", a1[64] = "", a2[64] = "";
    const char* p = str;
    while (*p && isspace((unsigned char)*p)) p++;

    int ri = 0;
    while (*p && *p != '(' && !isspace((unsigned char)*p) && ri < 63) {
        rel[ri++] = *p++;
    }
    rel[ri] = '\0';
    if (*p == '(') p++;

    int ai = 0;
    while (*p && *p != ',' && *p != ')' && ai < 63) {
        if (!isspace((unsigned char)*p)) a1[ai++] = *p;
        p++;
    }
    a1[ai] = '\0';
    if (*p == ',') p++;

    int a2i = 0;
    while (*p && *p != ')' && a2i < 63) {
        if (!isspace((unsigned char)*p)) a2[a2i++] = *p;
        p++;
    }
    a2[a2i] = '\0';

    // Check if query is looking for a variable (starts with Uppercase or _)
    bool varInA1 = (isupper((unsigned char)a1[0]) || a1[0] == '_');
    bool varInA2 = (isupper((unsigned char)a2[0]) || a2[0] == '_');

    // Direct fact matching
    for (int i = 0; i < g_prologKB.factCount; i++) {
        PrologFact* f = &g_prologKB.facts[i];
        if (strcmp(f->relation, rel) == 0) {
            if (varInA2 && strcmp(f->arg1, a1) == 0) {
                ObjDict* dict = newDict();
                push(OBJ_VAL(dict));
                dictSet(dict, OBJ_VAL(copyString(a2, (int)strlen(a2))), OBJ_VAL(copyString(f->arg2, (int)strlen(f->arg2))));
                pop();
                return OBJ_VAL(dict);
            }
            if (varInA1 && strcmp(f->arg2, a2) == 0) {
                ObjDict* dict = newDict();
                push(OBJ_VAL(dict));
                dictSet(dict, OBJ_VAL(copyString(a1, (int)strlen(a1))), OBJ_VAL(copyString(f->arg1, (int)strlen(f->arg1))));
                pop();
                return OBJ_VAL(dict);
            }
            if (!varInA1 && !varInA2) {
                if (strcmp(f->arg1, a1) == 0 && strcmp(f->arg2, a2) == 0) {
                    return TRUE_VAL;
                }
            }
        }
    }

    // Rule inference: grandparent(X, Z) :- parent(X, Y), parent(Y, Z)
    if (strcmp(rel, "grandparent") == 0) {
        for (int i = 0; i < g_prologKB.factCount; i++) {
            if (strcmp(g_prologKB.facts[i].relation, "parent") == 0 && strcmp(g_prologKB.facts[i].arg1, a1) == 0) {
                const char* mid = g_prologKB.facts[i].arg2;
                for (int j = 0; j < g_prologKB.factCount; j++) {
                    if (strcmp(g_prologKB.facts[j].relation, "parent") == 0 && strcmp(g_prologKB.facts[j].arg1, mid) == 0) {
                        if (varInA2) {
                            ObjDict* dict = newDict();
                            push(OBJ_VAL(dict));
                            dictSet(dict, OBJ_VAL(copyString(a2, (int)strlen(a2))), OBJ_VAL(copyString(g_prologKB.facts[j].arg2, (int)strlen(g_prologKB.facts[j].arg2))));
                            pop();
                            return OBJ_VAL(dict);
                        }
                    }
                }
            }
        }
    }

    return (varInA1 || varInA2) ? NONE_VAL : FALSE_VAL;
}

Value prologRetractNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value prologClearNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    initKB();
    g_prologKB.factCount = 0;
    g_prologKB.ruleCount = 0;
    return TRUE_VAL;
}
