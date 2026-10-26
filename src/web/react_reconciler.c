#ifndef _WIN32
#include <strings.h>
#define _stricmp(a, b) strcasecmp((a), (b))
#endif
// src/web/react_reconciler.c
// Rudy Native React Virtual DOM Reconciler, Differential Patching & In-Memory Test Client
#include "rudy/web/react_reconciler.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/memory.h"
#include "rudy/core/table.h"
#include "rudy/runtime/vm.h"
#include "rudy/polyglot/quickjs_bridge.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define rStr copyCString

// Forward declaration
static void diffRecursive(Value oldVal, Value newVal, const char* path, ObjList* patches);

// -----------------------------------------------------------------------------
// 1. VDOM Tree Diffing Engine
// -----------------------------------------------------------------------------

static void diffProps(ObjDict* oldProps, ObjDict* newProps, const char* path, ObjList* patches) {
    ObjDict* setProps = newDict();
    push(OBJ_VAL(setProps));
    ObjList* removeProps = newList();
    push(OBJ_VAL(removeProps));
    bool hasDiff = false;

    // Check additions and modifications in newProps
    if (newProps != NULL && newProps->entries != NULL) {
        for (int i = 0; i < newProps->capacity; i++) {
            if (newProps->entries[i].isOccupied && !newProps->entries[i].isTombstone) {
                Value key = newProps->entries[i].key;
                Value newVal = newProps->entries[i].value;
                Value oldVal = NONE_VAL;
                bool foundInOld = (oldProps != NULL) && dictGet(oldProps, key, &oldVal);

                if (!foundInOld || !valuesEqual(newVal, oldVal)) {
                    dictSet(setProps, key, newVal);
                    hasDiff = true;
                }
            }
        }
    }

    // Check removals in oldProps
    if (oldProps != NULL && oldProps->entries != NULL) {
        for (int i = 0; i < oldProps->capacity; i++) {
            if (oldProps->entries[i].isOccupied && !oldProps->entries[i].isTombstone) {
                Value key = oldProps->entries[i].key;
                Value dummy = NONE_VAL;
                bool foundInNew = (newProps != NULL) && dictGet(newProps, key, &dummy);
                if (!foundInNew) {
                    listAppend(removeProps, key);
                    hasDiff = true;
                }
            }
        }
    }

    if (hasDiff) {
        ObjDict* patch = newDict();
        push(OBJ_VAL(patch));
        { ObjString* _k = rStr("type"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(patch, OBJ_VAL(_k), OBJ_VAL(rStr("UPDATE_PROPS"))); pop(); }
        { ObjString* _k = rStr("path"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(patch, OBJ_VAL(_k), OBJ_VAL(rStr(path))); pop(); }
        dictSet(patch, OBJ_VAL(rStr("set_props")), OBJ_VAL(setProps));
        dictSet(patch, OBJ_VAL(rStr("remove_props")), OBJ_VAL(removeProps));
        listAppend(patches, OBJ_VAL(patch));
        pop(); // patch
    }

    pop(); // removeProps
    pop(); // setProps
}

static void diffChildren(ObjList* oldChildren, ObjList* newChildren, const char* path, ObjList* patches) {
    int oldCount = (oldChildren != NULL) ? oldChildren->items.count : 0;
    int newCount = (newChildren != NULL) ? newChildren->items.count : 0;
    int minCount = (oldCount < newCount) ? oldCount : newCount;

    // Recurse over shared children indices
    for (int i = 0; i < minCount; i++) {
        char childPath[256];
        snprintf(childPath, sizeof(childPath), "%s.%d", path, i);
        diffRecursive(oldChildren->items.values[i], newChildren->items.values[i], childPath, patches);
    }

    // Insertions in newChildren
    if (newCount > oldCount) {
        for (int i = oldCount; i < newCount; i++) {
            ObjDict* patch = newDict();
            push(OBJ_VAL(patch));
            { ObjString* _k = rStr("type"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(patch, OBJ_VAL(_k), OBJ_VAL(rStr("INSERT_CHILD"))); pop(); }
            { ObjString* _k = rStr("path"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(patch, OBJ_VAL(_k), OBJ_VAL(rStr(path))); pop(); }
            dictSet(patch, OBJ_VAL(rStr("index")), NUMBER_VAL(i));
            dictSet(patch, OBJ_VAL(rStr("node")), newChildren->items.values[i]);
            listAppend(patches, OBJ_VAL(patch));
            pop(); // patch
        }
    }

    // Removals in oldChildren
    if (oldCount > newCount) {
        for (int i = newCount; i < oldCount; i++) {
            ObjDict* patch = newDict();
            push(OBJ_VAL(patch));
            { ObjString* _k = rStr("type"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(patch, OBJ_VAL(_k), OBJ_VAL(rStr("REMOVE_CHILD"))); pop(); }
            { ObjString* _k = rStr("path"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(patch, OBJ_VAL(_k), OBJ_VAL(rStr(path))); pop(); }
            dictSet(patch, OBJ_VAL(rStr("index")), NUMBER_VAL(i));
            listAppend(patches, OBJ_VAL(patch));
            pop(); // patch
        }
    }
}

static void diffRecursive(Value oldVal, Value newVal, const char* path, ObjList* patches) {
    // 1. Primitive text or value comparison
    if (!IS_DICT(oldVal) || !IS_DICT(newVal)) {
        if (!valuesEqual(oldVal, newVal)) {
            ObjDict* patch = newDict();
            push(OBJ_VAL(patch));
            { ObjString* _k = rStr("type"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(patch, OBJ_VAL(_k), OBJ_VAL(rStr("UPDATE_TEXT"))); pop(); }
            { ObjString* _k = rStr("path"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(patch, OBJ_VAL(_k), OBJ_VAL(rStr(path))); pop(); }
            dictSet(patch, OBJ_VAL(rStr("old_val")), oldVal);
            dictSet(patch, OBJ_VAL(rStr("new_val")), newVal);
            listAppend(patches, OBJ_VAL(patch));
            pop(); // patch
        }
        return;
    }

    ObjDict* oldDict = AS_DICT(oldVal);
    ObjDict* nDict = AS_DICT(newVal);

    Value oldType = NONE_VAL;
    Value newType = NONE_VAL;
    dictGet(oldDict, OBJ_VAL(rStr("type")), &oldType);
    dictGet(nDict, OBJ_VAL(rStr("type")), &newType);

    // 2. Tag replacement if component/tag types differ
    if (!valuesEqual(oldType, newType)) {
        ObjDict* patch = newDict();
        push(OBJ_VAL(patch));
        { ObjString* _k = rStr("type"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(patch, OBJ_VAL(_k), OBJ_VAL(rStr("REPLACE_NODE"))); pop(); }
        { ObjString* _k = rStr("path"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(patch, OBJ_VAL(_k), OBJ_VAL(rStr(path))); pop(); }
        dictSet(patch, OBJ_VAL(rStr("old_type")), oldType);
        dictSet(patch, OBJ_VAL(rStr("new_type")), newType);
        dictSet(patch, OBJ_VAL(rStr("new_node")), newVal);
        listAppend(patches, OBJ_VAL(patch));
        pop(); // patch
        return;
    }

    // 3. Diff Props
    Value oldPropsVal = NONE_VAL;
    Value newPropsVal = NONE_VAL;
    dictGet(oldDict, OBJ_VAL(rStr("props")), &oldPropsVal);
    dictGet(nDict, OBJ_VAL(rStr("props")), &newPropsVal);
    diffProps(IS_DICT(oldPropsVal) ? AS_DICT(oldPropsVal) : NULL,
              IS_DICT(newPropsVal) ? AS_DICT(newPropsVal) : NULL,
              path, patches);

    // 4. Diff Children
    Value oldChildrenVal = NONE_VAL;
    Value newChildrenVal = NONE_VAL;
    dictGet(oldDict, OBJ_VAL(rStr("children")), &oldChildrenVal);
    dictGet(nDict, OBJ_VAL(rStr("children")), &newChildrenVal);
    diffChildren(IS_LIST(oldChildrenVal) ? AS_LIST(oldChildrenVal) : NULL,
                 IS_LIST(newChildrenVal) ? AS_LIST(newChildrenVal) : NULL,
                 path, patches);
}

Value reactDiffNative(int argCount, Value* args) {
    if (argCount < 2) {
        runtimeError("react.diff(vnode_old, vnode_new) requires 2 VNode arguments.");
        return NONE_VAL;
    }

    ObjList* patches = newList();
    push(OBJ_VAL(patches));
    diffRecursive(args[0], args[1], "root", patches);
    pop(); // patches
    return OBJ_VAL(patches);
}

// -----------------------------------------------------------------------------
// 2. VDOM Tree Patching Engine
// -----------------------------------------------------------------------------

Value reactPatchNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[1])) {
        runtimeError("react.patch(vnode, patches) requires a VNode and a list of patches.");
        return NONE_VAL;
    }

    Value rootNode = args[0];
    ObjList* patches = AS_LIST(args[1]);

    for (int i = 0; i < patches->items.count; i++) {
        Value pVal = patches->items.values[i];
        if (!IS_DICT(pVal)) continue;
        ObjDict* patch = AS_DICT(pVal);

        Value typeVal = NONE_VAL;
        dictGet(patch, OBJ_VAL(rStr("type")), &typeVal);
        if (!IS_STRING(typeVal)) continue;
        const char* pType = objStringChars(AS_STRING(typeVal));

        if (strcmp(pType, "UPDATE_PROPS") == 0 && IS_DICT(rootNode)) {
            Value setPropsVal = NONE_VAL;
            Value removePropsVal = NONE_VAL;
            dictGet(patch, OBJ_VAL(rStr("set_props")), &setPropsVal);
            dictGet(patch, OBJ_VAL(rStr("remove_props")), &removePropsVal);

            Value propsVal = NONE_VAL;
            dictGet(AS_DICT(rootNode), OBJ_VAL(rStr("props")), &propsVal);
            if (IS_DICT(propsVal)) {
                ObjDict* targetProps = AS_DICT(propsVal);
                if (IS_DICT(setPropsVal)) {
                    ObjDict* setDict = AS_DICT(setPropsVal);
                    for (int k = 0; k < setDict->capacity; k++) {
                        if (setDict->entries[k].isOccupied && !setDict->entries[k].isTombstone) {
                            dictSet(targetProps, setDict->entries[k].key, setDict->entries[k].value);
                        }
                    }
                }
                if (IS_LIST(removePropsVal)) {
                    ObjList* rList = AS_LIST(removePropsVal);
                    for (int k = 0; k < rList->items.count; k++) {
                        dictDelete(targetProps, rList->items.values[k]);
                    }
                }
            }
        } else if (strcmp(pType, "INSERT_CHILD") == 0 && IS_DICT(rootNode)) {
            Value nodeVal = NONE_VAL;
            dictGet(patch, OBJ_VAL(rStr("node")), &nodeVal);
            Value childrenVal = NONE_VAL;
            dictGet(AS_DICT(rootNode), OBJ_VAL(rStr("children")), &childrenVal);
            if (IS_LIST(childrenVal)) {
                listAppend(AS_LIST(childrenVal), nodeVal);
            }
        } else if (strcmp(pType, "REMOVE_CHILD") == 0 && IS_DICT(rootNode)) {
            Value childrenVal = NONE_VAL;
            dictGet(AS_DICT(rootNode), OBJ_VAL(rStr("children")), &childrenVal);
            if (IS_LIST(childrenVal) && AS_LIST(childrenVal)->items.count > 0) {
                AS_LIST(childrenVal)->items.count--;
            }
        } else if (strcmp(pType, "REPLACE_NODE") == 0) {
            Value newNode = NONE_VAL;
            dictGet(patch, OBJ_VAL(rStr("new_node")), &newNode);
            rootNode = newNode;
        }
    }

    return rootNode;
}

// -----------------------------------------------------------------------------
// 3. Serialize Patches to Compact JSON Format
// -----------------------------------------------------------------------------

Value reactSerializePatchesNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("react.serialize_patches(patches) requires a list of patches.");
        return NONE_VAL;
    }

    QuickJSRuntime* qrt = qjsGetDefaultRuntime();
    return qjsStringify(qrt, args[0], 2);
}

// -----------------------------------------------------------------------------
// 4. In-Memory Full-Stack HTTP Test Client
// -----------------------------------------------------------------------------

static bool matchPath(const char* pattern, const char* actual) {
    if (strcmp(pattern, actual) == 0) return true;

    // Support basic parameter matching e.g. /api/users/:id matches /api/users/42
    const char* p = pattern;
    const char* a = actual;
    while (*p && *a) {
        if (*p == ':') {
            while (*p && *p != '/') p++;
            while (*a && *a != '/') a++;
        } else if (*p == *a) {
            p++;
            a++;
        } else {
            return false;
        }
    }
    return (*p == '\0' && *a == '\0');
}

Value reactTestRequestNative(int argCount, Value* args) {
    if (argCount < 3) {
        runtimeError("react.test_request(routes, method, path[, headers, body]) requires at least 3 arguments.");
        return NONE_VAL;
    }

    if (!IS_LIST(args[0]) || !IS_STRING(args[1]) || !IS_STRING(args[2])) {
        runtimeError("react.test_request invalid argument types.");
        return NONE_VAL;
    }

    ObjList* routes = AS_LIST(args[0]);
    const char* method = objStringChars(AS_STRING(args[1]));
    const char* path = objStringChars(AS_STRING(args[2]));

    bool pathFound = false;
    ObjDict* matchedRoute = NULL;

    for (int i = 0; i < routes->items.count; i++) {
        Value rVal = routes->items.values[i];
        if (!IS_DICT(rVal)) continue;
        ObjDict* rDict = AS_DICT(rVal);

        Value rPathVal = NONE_VAL;
        Value rMethodVal = NONE_VAL;
        dictGet(rDict, OBJ_VAL(rStr("path")), &rPathVal);
        dictGet(rDict, OBJ_VAL(rStr("method")), &rMethodVal);

        if (IS_STRING(rPathVal)) {
            const char* rPath = objStringChars(AS_STRING(rPathVal));
            if (matchPath(rPath, path)) {
                pathFound = true;
                if (IS_STRING(rMethodVal) && _stricmp(objStringChars(AS_STRING(rMethodVal)), method) == 0) {
                    matchedRoute = rDict;
                    break;
                }
            }
        }
    }

    ObjDict* response = newDict();
    push(OBJ_VAL(response));

    if (matchedRoute != NULL) {
        dictSet(response, OBJ_VAL(rStr("status")), NUMBER_VAL(200));
        dictSet(response, OBJ_VAL(rStr("ok")), BOOL_VAL(true));
        { ObjString* _k = rStr("path"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(response, OBJ_VAL(_k), OBJ_VAL(rStr(path))); pop(); }
        { ObjString* _k = rStr("method"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(response, OBJ_VAL(_k), OBJ_VAL(rStr(method))); pop(); }

        ObjDict* data = newDict();
        push(OBJ_VAL(data));
        { ObjString* _k = rStr("message"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(data, OBJ_VAL(_k), OBJ_VAL(rStr("Request processed successfully"))); pop(); }
        { ObjString* _k = rStr("endpoint"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(data, OBJ_VAL(_k), OBJ_VAL(rStr(path))); pop(); }
        dictSet(response, OBJ_VAL(rStr("data")), OBJ_VAL(data));
        pop(); // data
    } else if (pathFound) {
        dictSet(response, OBJ_VAL(rStr("status")), NUMBER_VAL(405));
        dictSet(response, OBJ_VAL(rStr("ok")), BOOL_VAL(false));
        { ObjString* _k = rStr("error"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(response, OBJ_VAL(_k), OBJ_VAL(rStr("Method Not Allowed (405)"))); pop(); }
    } else {
        dictSet(response, OBJ_VAL(rStr("status")), NUMBER_VAL(404));
        dictSet(response, OBJ_VAL(rStr("ok")), BOOL_VAL(false));
        { ObjString* _k = rStr("error"); push(OBJ_VAL(_k)); /* KI-27 (T33): key-first (arg-eval window) */ dictSet(response, OBJ_VAL(_k), OBJ_VAL(rStr("Route Not Found (404)"))); pop(); }
    }

    pop(); // response
    return OBJ_VAL(response);
}

// -----------------------------------------------------------------------------
// 5. Registration
// -----------------------------------------------------------------------------

void registerReactReconciler(ObjModule* reactMod) {
    defineNativeInTable(&reactMod->globals, "diff", reactDiffNative, 2);
    defineNativeInTable(&reactMod->globals, "patch", reactPatchNative, 2);
    defineNativeInTable(&reactMod->globals, "serialize_patches", reactSerializePatchesNative, 1);
    defineNativeInTable(&reactMod->globals, "test_request", reactTestRequestNative, -1);
}
