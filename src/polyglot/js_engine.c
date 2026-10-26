#include "rudy/polyglot/js_engine.h"
#include "rudy/polyglot/v8_engine.h"
#include "rudy/polyglot/node_compat.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

static bool jsEngineInitialized = false;

void initJsEngine(void) {
    jsEngineInitialized = true;
    v8EngineReset();
    initNodeCompat();
}

void freeJsEngine(void) {
    jsEngineInitialized = false;
    v8EngineReset();
    freeNodeCompat();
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
    push(OBJ_VAL(tagStr)); /* T32: root across attr/children parsing */

    ObjDict* propsDict = newDict();
    push(OBJ_VAL(propsDict));

    // Parse attributes
    p = skipWs(p);
    while (*p && *p != '>' && *p != '/') {
        const char* attrStart = p;
        while (*p && (isalnum((unsigned char)*p) || *p == '_' || *p == '-')) p++;
        int attrLen = (int)(p - attrStart);
        ObjString* attrName = copyString(attrStart, attrLen);
        push(OBJ_VAL(attrName)); /* T32: root across attrVal construction */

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
        pop(); /* T32: attrName */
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
    pop(); // tagStr (T32)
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
        size_t needed = strlen(objStringChars(tag)) + 16;
        while (*len + needed >= *cap) { *cap *= 2; *buf = (char*)realloc(*buf, *cap); }
        *len += sprintf(*buf + *len, "<%s", objStringChars(tag));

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
                        const char* propName = (strcmp(objStringChars(kStr), "className") == 0) ? "class" : objStringChars(kStr);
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
        needed = strlen(objStringChars(tag)) + 8;
        while (*len + needed >= *cap) { *cap *= 2; *buf = (char*)realloc(*buf, *cap); }
        *len += sprintf(*buf + *len, "</%s>", objStringChars(tag));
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

Value jsEvalCode(const char* jsSource) {
    if (!jsSource) return NONE_VAL;
    const char* p = skipWs(jsSource);
    if (*p == '<') {
        return jsEvalJsx(p);
    }
    return v8Eval(v8GetDefaultEngine(), jsSource, "<eval>");
}

Value jsCallFunction(const char* funcName, int argc, Value* args) {
    return v8CallFunction(v8GetDefaultEngine(), funcName, argc, args);
}

Value jsRequire(const char* moduleName) {
    return nodeRequire(moduleName);
}

Value jsRequireModule(const char* moduleName) {
    return nodeRequire(moduleName);
}

int runJsFile(const char* filePath) {
    return nodeRunScript(filePath, 0, NULL);
}