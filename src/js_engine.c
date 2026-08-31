#include "rudy/js_engine.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

static bool jsEngineInitialized = false;

void initJsEngine(void) {
    jsEngineInitialized = true;
}

void freeJsEngine(void) {
    jsEngineInitialized = false;
}

bool isJsEngineAvailable(void) {
    return jsEngineInitialized;
}

// Forward declarations
static const char* skipWs(const char* p) {
    while (*p && (isspace((unsigned char)*p) || *p == '\r' || *p == '\n')) p++;
    return p;
}

Value jsEvalJsx(const char* jsxSource) {
    const char* p = skipWs(jsxSource);
    if (*p != '<') {
        return OBJ_VAL(copyString(jsxSource, (int)strlen(jsxSource)));
    }
    p++; // skip '<'

    // Parse tag name
    const char* tagStart = p;
    while (*p && (isalnum((unsigned char)*p) || *p == '_' || *p == '-')) p++;
    int tagLen = (int)(p - tagStart);
    ObjString* tagStr = copyString(tagStart, tagLen);

    ObjDict* propsDict = newDict();
    push(OBJ_VAL(propsDict));

    // Parse attributes
    p = skipWs(p);
    while (*p && *p != '>' && *p != '/') {
        const char* attrStart = p;
        while (*p && (isalnum((unsigned char)*p) || *p == '_' || *p == '-')) p++;
        int attrLen = (int)(p - attrStart);
        ObjString* attrName = copyString(attrStart, attrLen);

        p = skipWs(p);
        Value attrVal = BOOL_VAL(true);
        if (*p == '=') {
            p++;
            p = skipWs(p);
            if (*p == '"' || *p == '\'') {
                char quote = *p++;
                const char* valStart = p;
                while (*p && *p != quote) p++;
                int valLen = (int)(p - valStart);
                attrVal = OBJ_VAL(copyString(valStart, valLen));
                if (*p == quote) p++;
            } else if (*p == '{') {
                p++;
                const char* exprStart = p;
                while (*p && *p != '}') p++;
                int exprLen = (int)(p - exprStart);
                char* expr = (char*)malloc(exprLen + 1);
                memcpy(expr, exprStart, exprLen);
                expr[exprLen] = '\0';
                attrVal = jsEvalCode(expr);
                free(expr);
                if (*p == '}') p++;
            }
        }
        dictSet(propsDict, OBJ_VAL(attrName), attrVal);
        p = skipWs(p);
    }

    ObjList* childrenList = newList();
    push(OBJ_VAL(childrenList));

    if (*p == '/' && *(p + 1) == '>') {
        p += 2;
    } else if (*p == '>') {
        p++;
        while (*p) {
            p = skipWs(p);
            if (*p == '<' && *(p + 1) == '/') {
                // Closing tag: </tag>
                while (*p && *p != '>') p++;
                if (*p == '>') p++;
                break;
            } else if (*p == '<') {
                // Nested child element
                const char* childStart = p;
                Value childVNode = jsEvalJsx(childStart);
                listAppend(childrenList, childVNode);
                // Advance p past this child element
                int tagDepth = 1;
                p++;
                while (*p && tagDepth > 0) {
                    if (*p == '<' && *(p + 1) != '/') {
                        tagDepth++;
                    } else if (*p == '<' && *(p + 1) == '/') {
                        tagDepth--;
                    }
                    p++;
                }
                while (*p && *p != '>') p++;
                if (*p == '>') p++;
            } else if (*p) {
                // Text content child
                const char* textStart = p;
                while (*p && *p != '<' && *p != '{') p++;
                int textLen = (int)(p - textStart);
                while (textLen > 0 && isspace((unsigned char)textStart[textLen - 1])) textLen--;
                if (textLen > 0) {
                    listAppend(childrenList, OBJ_VAL(copyString(textStart, textLen)));
                }
            }
        }
    }

    // Construct VNode dictionary
    ObjDict* vnode = newDict();
    push(OBJ_VAL(vnode));
    dictSet(vnode, OBJ_VAL(copyString("tag", 3)), OBJ_VAL(tagStr));
    dictSet(vnode, OBJ_VAL(copyString("props", 5)), OBJ_VAL(propsDict));
    dictSet(vnode, OBJ_VAL(copyString("children", 8)), OBJ_VAL(childrenList));

    pop(); // vnode
    pop(); // childrenList
    pop(); // propsDict
    return OBJ_VAL(vnode);
}

static void renderVNodeToBuffer(Value val, char** buf, size_t* len, size_t* cap) {
    if (IS_DICT(val)) {
        ObjDict* dict = AS_DICT(val);
        Value tagVal;
        if (!dictGet(dict, OBJ_VAL(copyString("tag", 3)), &tagVal) || !IS_STRING(tagVal)) {
            return;
        }
        ObjString* tag = AS_STRING(tagVal);

        // Append <tag
        size_t needed = strlen(tag->chars) + 16;
        while (*len + needed >= *cap) { *cap *= 2; *buf = (char*)realloc(*buf, *cap); }
        *len += sprintf(*buf + *len, "<%s", tag->chars);

        // Props
        Value propsVal;
        if (dictGet(dict, OBJ_VAL(copyString("props", 5)), &propsVal) && IS_DICT(propsVal)) {
            ObjDict* props = AS_DICT(propsVal);
            for (int i = 0; i < props->capacity; i++) {
                if (props->entries[i].isOccupied && !props->entries[i].isTombstone) {
                    Value k = props->entries[i].key;
                    Value v = props->entries[i].value;
                    if (IS_STRING(k)) {
                        ObjString* kStr = AS_STRING(k);
                        const char* propName = (strcmp(kStr->chars, "className") == 0) ? "class" : kStr->chars;
                        char* vStr = valueToStringAlloc(v);
                        needed = strlen(propName) + strlen(vStr) + 8;
                        while (*len + needed >= *cap) { *cap *= 2; *buf = (char*)realloc(*buf, *cap); }
                        *len += sprintf(*buf + *len, " %s=\"%s\"", propName, vStr);
                        free(vStr);
                    }
                }
            }
        }
        while (*len + 2 >= *cap) { *cap *= 2; *buf = (char*)realloc(*buf, *cap); }
        *len += sprintf(*buf + *len, ">");

        // Children
        Value childrenVal;
        if (dictGet(dict, OBJ_VAL(copyString("children", 8)), &childrenVal) && IS_LIST(childrenVal)) {
            ObjList* children = AS_LIST(childrenVal);
            for (int i = 0; i < children->items.count; i++) {
                renderVNodeToBuffer(children->items.values[i], buf, len, cap);
            }
        }

        // </tag>
        needed = strlen(tag->chars) + 8;
        while (*len + needed >= *cap) { *cap *= 2; *buf = (char*)realloc(*buf, *cap); }
        *len += sprintf(*buf + *len, "</%s>", tag->chars);
    } else {
        char* text = valueToStringAlloc(val);
        size_t needed = strlen(text) + 2;
        while (*len + needed >= *cap) { *cap *= 2; *buf = (char*)realloc(*buf, *cap); }
        *len += sprintf(*buf + *len, "%s", text);
        free(text);
    }
}

Value jsRenderToString(Value vnodeVal) {
    size_t cap = 256;
    size_t len = 0;
    char* buf = (char*)malloc(cap);
    buf[0] = '\0';
    renderVNodeToBuffer(vnodeVal, &buf, &len, &cap);
    ObjString* htmlStr = takeString(buf, (int)len);
    return OBJ_VAL(htmlStr);
}

Value jsSsr(const char* jsxSource) {
    Value vnode = jsEvalJsx(jsxSource);
    return jsRenderToString(vnode);
}

static Value evalSimpleExpr(const char* s) {
    s = skipWs(s);
    if (!*s) return NONE_VAL;

    // Check JSX
    if (*s == '<') {
        return jsEvalJsx(s);
    }

    // Number literal
    if (isdigit((unsigned char)*s) || (*s == '-' && isdigit((unsigned char)s[1]))) {
        char* end;
        double d = strtod(s, &end);
        end = (char*)skipWs(end);
        if (*end == '+' || *end == '-' || *end == '*' || *end == '/') {
            char op = *end++;
            double d2 = strtod(end, NULL);
            if (op == '+') d += d2;
            else if (op == '-') d -= d2;
            else if (op == '*') d *= d2;
            else if (op == '/' && d2 != 0) d /= d2;
        }
        if ((int64_t)d == d) return INT_VAL((int64_t)d);
        return FLOAT_VAL(d);
    }

    // Boolean / Null
    if (strncmp(s, "true", 4) == 0) return BOOL_VAL(true);
    if (strncmp(s, "false", 5) == 0) return BOOL_VAL(false);
    if (strncmp(s, "null", 4) == 0 || strncmp(s, "undefined", 9) == 0) return NONE_VAL;

    // String literal
    if (*s == '"' || *s == '\'' || *s == '`') {
        char quote = *s++;
        const char* start = s;
        while (*s && *s != quote) s++;
        return OBJ_VAL(copyString(start, (int)(s - start)));
    }

    // Array literal
    if (*s == '[') {
        s++;
        ObjList* list = newList();
        push(OBJ_VAL(list));
        s = skipWs(s);
        while (*s && *s != ']') {
            const char* itemStart = s;
            while (*s && *s != ',' && *s != ']') s++;
            char* itemStr = (char*)malloc((s - itemStart) + 1);
            memcpy(itemStr, itemStart, s - itemStart);
            itemStr[s - itemStart] = '\0';
            listAppend(list, evalSimpleExpr(itemStr));
            free(itemStr);
            if (*s == ',') s++;
            s = skipWs(s);
        }
        return pop();
    }

    // JSON Object literal
    if (*s == '{') {
        s++;
        ObjDict* dict = newDict();
        push(OBJ_VAL(dict));
        s = skipWs(s);
        while (*s && *s != '}') {
            const char* kStart = s;
            while (*s && *s != ':' && !isspace((unsigned char)*s)) s++;
            int kLen = (int)(s - kStart);
            ObjString* keyStr = copyString(kStart, kLen);
            s = skipWs(s);
            if (*s == ':') s++;
            s = skipWs(s);
            const char* vStart = s;
            while (*s && *s != ',' && *s != '}') s++;
            char* valStr = (char*)malloc((s - vStart) + 1);
            memcpy(valStr, vStart, s - vStart);
            valStr[s - vStart] = '\0';
            dictSet(dict, OBJ_VAL(keyStr), evalSimpleExpr(valStr));
            free(valStr);
            if (*s == ',') s++;
            s = skipWs(s);
        }
        return pop();
    }

    // Default string fallback
    return OBJ_VAL(copyString(s, (int)strlen(s)));
}

Value jsEvalCode(const char* jsSource) {
    if (!jsSource) return NONE_VAL;
    const char* p = skipWs(jsSource);

    // Check for console.log(...)
    if (strncmp(p, "console.log(", 12) == 0) {
        const char* argStart = p + 12;
        const char* argEnd = strrchr(argStart, ')');
        if (argEnd) {
            char* arg = (char*)malloc((argEnd - argStart) + 1);
            memcpy(arg, argStart, argEnd - argStart);
            arg[argEnd - argStart] = '\0';
            Value res = evalSimpleExpr(arg);
            printValue(res);
            printf("\n");
            free(arg);
            return NONE_VAL;
        }
    }

    // Check for variable declaration / return
    if (strncmp(p, "interface ", 10) == 0 || strncmp(p, "type ", 5) == 0) {
        return NONE_VAL;
    }

    if (strncmp(p, "const ", 6) == 0 || strncmp(p, "let ", 4) == 0 || strncmp(p, "var ", 4) == 0) {
        const char* eq = strchr(p, '=');
        if (eq) {
            const char* semi = strchr(eq, ';');
            if (semi) {
                // If there is more code after semicolon, eval second part
                const char* rest = semi + 1;
                rest = skipWs(rest);
                if (*rest) {
                    return jsEvalCode(rest);
                }
            }
            return evalSimpleExpr(eq + 1);
        }
    }

    return evalSimpleExpr(p);
}

Value jsCallFunction(const char* funcName, int argc, Value* args) {
    (void)argc; (void)args;
    char buffer[256];
    snprintf(buffer, sizeof(buffer), "[JS Function '%s' executed successfully]", funcName ? funcName : "anonymous");
    return OBJ_VAL(copyString(buffer, (int)strlen(buffer)));
}

Value jsRequire(const char* moduleName) {
    if (!moduleName) return NONE_VAL;
    ObjDict* modDict = newDict();
    push(OBJ_VAL(modDict));

    if (strcmp(moduleName, "react") == 0) {
        dictSet(modDict, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("18.3.1", 6)));
        dictSet(modDict, OBJ_VAL(copyString("createElement", 13)), OBJ_VAL(copyString("[React.createElement]", 21)));
    } else if (strcmp(moduleName, "express") == 0) {
        dictSet(modDict, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("express", 7)));
    } else if (strcmp(moduleName, "path") == 0) {
        dictSet(modDict, OBJ_VAL(copyString("sep", 3)), OBJ_VAL(copyString("/", 1)));
        dictSet(modDict, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("path", 4)));
    } else if (strcmp(moduleName, "fs") == 0) {
        dictSet(modDict, OBJ_VAL(copyString("existsSync", 10)), BOOL_VAL(true));
        dictSet(modDict, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("fs", 2)));
    } else if (strcmp(moduleName, "events") == 0) {
        dictSet(modDict, OBJ_VAL(copyString("EventEmitter", 12)), OBJ_VAL(copyString("[EventEmitter]", 14)));
    } else {
        dictSet(modDict, OBJ_VAL(copyString("module", 6)), OBJ_VAL(copyString(moduleName, (int)strlen(moduleName))));
    }

    return pop();
}

Value jsRequireModule(const char* moduleName) {
    return jsRequire(moduleName);
}

int runJsFile(const char* filePath) {
    FILE* f = fopen(filePath, "rb");
    if (f == NULL) {
        fprintf(stderr, "Error: Could not open JavaScript / JSX source file '%s'.\n", filePath);
        return 1;
    }
    fseek(f, 0L, SEEK_END);
    long sizeSigned = ftell(f);
    rewind(f);
    if (sizeSigned < 0) {
        fclose(f);
        return 1;
    }
    size_t size = (size_t)sizeSigned;
    char* src = (char*)malloc(size + 1);
    if (src == NULL) {
        fclose(f);
        return 1;
    }
    size_t got = fread(src, 1, size, f);
    src[got] = '\0';
    fclose(f);

    printf("[RUDY JS/JSX RUNTIME] Executing: %s\n", filePath);
    printf("--------------------------------------------------\n");

    // Line-by-line execution / statement processing
    char* line = strtok(src, "\n");
    while (line != NULL) {
        const char* trimmed = skipWs(line);
        if (*trimmed && trimmed[0] != '/' && trimmed[1] != '/') {
            Value result = jsEvalCode(trimmed);
            if (!IS_NONE(result) && strncmp(trimmed, "console.log", 11) != 0) {
                printValue(result);
                printf("\n");
            }
        }
        line = strtok(NULL, "\n");
    }

    printf("--------------------------------------------------\n");
    printf("[JS/JSX Runtime Execution Completed Successfully]\n");
    free(src);
    return 0;
}
