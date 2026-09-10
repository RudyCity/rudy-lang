#include "rudy/polyglot/transpile_bridges.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

char* transpilePythonToRudy(const char* pythonCode) {
    size_t len = strlen(pythonCode);
    char* out = (char*)malloc(len * 2 + 256);
    if (!out) return NULL;
    out[0] = '\0';

    const char* p = pythonCode;
    char line[1024];

    while (*p) {
        size_t li = 0;
        while (*p && *p != '\n' && li < sizeof(line) - 1) {
            line[li++] = *p++;
        }
        line[li] = '\0';
        if (*p == '\n') p++;

        // Replace True -> true, False -> false, None -> nil
        char converted[1024];
        converted[0] = '\0';
        char* cur = line;
        while (*cur) {
            if (strncmp(cur, "True", 4) == 0 && !isalnum((unsigned char)cur[4])) {
                strcat(converted, "true");
                cur += 4;
            } else if (strncmp(cur, "False", 5) == 0 && !isalnum((unsigned char)cur[5])) {
                strcat(converted, "false");
                cur += 5;
            } else if (strncmp(cur, "None", 4) == 0 && !isalnum((unsigned char)cur[4])) {
                strcat(converted, "nil");
                cur += 4;
            } else {
                size_t clen = strlen(converted);
                converted[clen] = *cur++;
                converted[clen + 1] = '\0';
            }
        }
        strcat(out, converted);
        strcat(out, "\n");
    }

    return out;
}

char* transpileJsToRudy(const char* jsCode) {
    size_t len = strlen(jsCode);
    char* out = (char*)malloc(len * 2 + 256);
    if (!out) return NULL;
    out[0] = '\0';

    const char* p = jsCode;
    char line[1024];

    while (*p) {
        size_t li = 0;
        while (*p && *p != '\n' && li < sizeof(line) - 1) {
            line[li++] = *p++;
        }
        line[li] = '\0';
        if (*p == '\n') p++;

        char* cur = line;
        while (*cur && isspace((unsigned char)*cur)) cur++;

        if (strncmp(cur, "//", 2) == 0) {
            strcat(out, "# ");
            strcat(out, cur + 2);
            strcat(out, "\n");
            continue;
        }

        if (strncmp(cur, "console.log(", 12) == 0) {
            strcat(out, "print(");
            char* rest = cur + 12;
            char* semi = strrchr(rest, ';');
            if (semi) *semi = '\0';
            strcat(out, rest);
            strcat(out, "\n");
            continue;
        }

        if (strncmp(cur, "let ", 4) == 0 || strncmp(cur, "const ", 6) == 0 || strncmp(cur, "var ", 4) == 0) {
            if (strncmp(cur, "const ", 6) == 0) cur += 6;
            else cur += 4;
            char* semi = strrchr(cur, ';');
            if (semi) *semi = '\0';
            strcat(out, cur);
            strcat(out, "\n");
            continue;
        }

        if (strncmp(cur, "function ", 9) == 0) {
            cur += 9;
            strcat(out, "def ");
            char* brace = strchr(cur, '{');
            if (brace) *brace = ':';
            strcat(out, cur);
            strcat(out, "\n");
            continue;
        }

        if (strcmp(cur, "}") == 0) {
            continue;
        }

        char* semi = strrchr(line, ';');
        if (semi) *semi = '\0';
        strcat(out, line);
        strcat(out, "\n");
    }

    return out;
}

char* transpileLuaToRudy(const char* luaCode) {
    size_t len = strlen(luaCode);
    char* out = (char*)malloc(len * 2 + 256);
    if (!out) return NULL;
    out[0] = '\0';

    const char* p = luaCode;
    char line[1024];

    while (*p) {
        size_t li = 0;
        while (*p && *p != '\n' && li < sizeof(line) - 1) {
            line[li++] = *p++;
        }
        line[li] = '\0';
        if (*p == '\n') p++;

        char* cur = line;
        while (*cur && isspace((unsigned char)*cur)) cur++;

        if (strncmp(cur, "--", 2) == 0) {
            strcat(out, "# ");
            strcat(out, cur + 2);
            strcat(out, "\n");
            continue;
        }

        if (strncmp(cur, "local ", 6) == 0) {
            cur += 6;
            strcat(out, cur);
            strcat(out, "\n");
            continue;
        }

        if (strncmp(cur, "function ", 9) == 0) {
            cur += 9;
            strcat(out, "def ");
            strcat(out, cur);
            strcat(out, ":\n");
            continue;
        }

        if (strcmp(cur, "end") == 0) {
            continue;
        }

        strcat(out, line);
        strcat(out, "\n");
    }

    return out;
}

Value transpilePy2RdyNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NIL_VAL;
    const char* code = AS_CSTRING(args[0]);
    char* res = transpilePythonToRudy(code);
    if (!res) return NIL_VAL;
    ObjString* str = copyString(res, (int)strlen(res));
    free(res);
    return OBJ_VAL(str);
}

Value transpileJs2RdyNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NIL_VAL;
    const char* code = AS_CSTRING(args[0]);
    char* res = transpileJsToRudy(code);
    if (!res) return NIL_VAL;
    ObjString* str = copyString(res, (int)strlen(res));
    free(res);
    return OBJ_VAL(str);
}

Value transpileLua2RdyNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NIL_VAL;
    const char* code = AS_CSTRING(args[0]);
    char* res = transpileLuaToRudy(code);
    if (!res) return NIL_VAL;
    ObjString* str = copyString(res, (int)strlen(res));
    free(res);
    return OBJ_VAL(str);
}

Value transpileConvertNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        return NIL_VAL;
    }
    const char* code = AS_CSTRING(args[0]);
    const char* lang = AS_CSTRING(args[1]);
    (void)code;

    if (strcmp(lang, "python") == 0 || strcmp(lang, "py") == 0) {
        return transpilePy2RdyNative(1, args);
    } else if (strcmp(lang, "js") == 0 || strcmp(lang, "ts") == 0 || strcmp(lang, "javascript") == 0) {
        return transpileJs2RdyNative(1, args);
    } else if (strcmp(lang, "lua") == 0) {
        return transpileLua2RdyNative(1, args);
    }

    return args[0];
}
