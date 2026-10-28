// =============================================================================
// react_server_actions.c — React 19 Server Actions & Suspense Streaming SSR
// =============================================================================
// Provides:
// 1. Direct RPC Server Actions ('use server') with auto-signed Action IDs
// 2. Out-of-order Suspense streaming SSR (render_to_stream) with template swaps
// 3. Document Head & OpenGraph metadata hoisting into SSR HTML shells
// =============================================================================

#include "rudy/web/react_server_actions.h"
#include "rudy/web/react_engine.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static Table serverActionRegistry;
static bool serverActionRegistryInitialized = false;

/* KI-27 (T33): exposed so markRoots can keep the registry's registered ids and
 * closures alive; a C-static Table is otherwise invisible to the GC. */
Table* reactGetServerActionRegistry(void) {
    return &serverActionRegistry;
}

/* Task 51: the registry is a C-static Table whose keys/values are GC objects
 * allocated in the CURRENT VM's heap. freeVM() releases that whole heap, so
 * the entries must be dropped at teardown or the next VM's markRoots (KI-27/
 * T33 marks this table) reads freed memory - the heap-use-after-free found
 * by the Task 50 ASan leg (suite 200/222). Re-registration after a reset
 * lazily re-initializes the table via ensureRegistryInit(). */
void reactResetServerActionRegistry(void) {
    freeTable(&serverActionRegistry);
    serverActionRegistryInitialized = false;
}
static uint32_t suspenseCounter = 1000;
static char activeHeadBuffer[4096] = "";

static void ensureRegistryInit(void) {
    if (!serverActionRegistryInitialized) {
        initTable(&serverActionRegistry);
        serverActionRegistryInitialized = true;
    }
}

// -----------------------------------------------------------------------------
// 1. Server Actions ('use server') & Direct RPC Dispatch
// -----------------------------------------------------------------------------

Value reactServerActionNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("react.server_action requires at least a callable function.");
        return NONE_VAL;
    }

    Value fnVal = args[0];
    if (!IS_CLOSURE(fnVal) && !IS_FUNCTION(fnVal) && !IS_NATIVE(fnVal)) {
        runtimeError("react.server_action argument must be a callable function or closure.");
        return NONE_VAL;
    }

    ensureRegistryInit();

    const char* actionName = "anonymous_action";
    if (argCount >= 2 && IS_STRING(args[1])) {
        actionName = objStringChars(AS_STRING(args[1]));
    } else if (IS_CLOSURE(fnVal)) {
        ObjClosure* cl = AS_CLOSURE(fnVal);
        if (cl->function && cl->function->name) {
            actionName = objStringChars(cl->function->name);
        }
    } else if (IS_FUNCTION(fnVal)) {
        ObjFunction* fn = AS_FUNCTION(fnVal);
        if (fn->name) actionName = objStringChars(fn->name);
    }

    // Generate unique action ID: $ACTION_<name>_<counter>
    static uint32_t actionSeq = 100;
    char actionId[128];
    snprintf(actionId, sizeof(actionId), "$ACTION_%s_%u", actionName, ++actionSeq);

    ObjString* idObj = copyString(actionId, (int)strlen(actionId));
    push(OBJ_VAL(idObj)); /* T32: keep rooted until stored in actionDesc */
    tableSet(&serverActionRegistry, idObj, fnVal);

    // Return Server Action descriptor object
    ObjDict* actionDesc = newDict();
    push(OBJ_VAL(actionDesc));
    dictSetByCString(actionDesc, "$$typeof", OBJ_VAL(copyString("react.server_action", 19)));
    dictSetByCString(actionDesc, "action_id", OBJ_VAL(idObj)); /* T32 */
    dictSetByCString(actionDesc, "name", OBJ_VAL(copyString(actionName, (int)strlen(actionName)))); /* T32 */
    dictSetByCString(actionDesc, "execute", fnVal); /* T32 */
    pop(); pop(); /* T32: actionDesc, idObj */

    return OBJ_VAL(actionDesc);
}

Value reactDispatchActionNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("react.dispatch_action requires an action_id string or action descriptor.");
        return NONE_VAL;
    }

    ensureRegistryInit();

    ObjString* idObj = NULL;
    if (IS_STRING(args[0])) {
        idObj = AS_STRING(args[0]);
    } else if (IS_DICT(args[0])) {
        Value idVal;
        if (dictGet(AS_DICT(args[0]), OBJ_VAL(copyString("action_id", 9)), &idVal) && IS_STRING(idVal)) {
            idObj = AS_STRING(idVal);
        }
    }

    if (!idObj) {
        runtimeError("Invalid action identifier passed to react.dispatch_action.");
        return NONE_VAL;
    }

    Value fnVal;
    if (!tableGet(&serverActionRegistry, idObj, &fnVal)) {
        ObjDict* errRes = newDict();
        push(OBJ_VAL(errRes));
        dictSetByCString(errRes, "status", OBJ_VAL(copyString("error", 5)));
        dictSet(errRes, OBJ_VAL(copyString("code", 4)), INT_VAL(404));
        dictSetByCString(errRes, "message", OBJ_VAL(copyString("Server action not registered.", 29)));
        pop();
        return OBJ_VAL(errRes);
    }

    Value payload = (argCount >= 2) ? args[1] : NONE_VAL;
    Value callArgs[1] = { payload };
    Value resVal = callRudyFunction(fnVal, (argCount >= 2) ? 1 : 0, (argCount >= 2) ? callArgs : NULL);
    gcProtectTemp(resVal); /* KI-27 (T33): the action result is an unrooted C local
                            * across okRes construction (stored dangling) */

    ObjDict* okRes = newDict();
    push(OBJ_VAL(okRes));
    dictSetByCString(okRes, "status", OBJ_VAL(copyString("success", 7)));
    dictSet(okRes, OBJ_VAL(copyString("action_id", 9)), OBJ_VAL(idObj));
    dictSet(okRes, OBJ_VAL(copyString("data", 4)), resVal);
    pop();
    gcPopTemps(1); /* KI-27 (T33) */

    return OBJ_VAL(okRes);
}

// -----------------------------------------------------------------------------
// 2. Suspense Component & Streaming SSR Engine
// -----------------------------------------------------------------------------

Value reactSuspenseNative(int argCount, Value* args) {
    ObjDict* props = (argCount >= 1 && IS_DICT(args[0])) ? AS_DICT(args[0]) : newDict();
    push(OBJ_VAL(props));

    ObjDict* vnode = newDict();
    push(OBJ_VAL(vnode));
    dictSetByCString(vnode, "type", OBJ_VAL(copyString("Suspense", 8)));
    dictSet(vnode, OBJ_VAL(copyString("props", 5)), OBJ_VAL(props));

    pop(); // vnode
    pop(); // props
    return OBJ_VAL(vnode);
}

static void appendStreamChunk(ObjList* chunks, const char* str) {
    if (!str || !*str) return;
    ObjString* s = copyString(str, (int)strlen(str));
    push(OBJ_VAL(s));
    listAppend(chunks, OBJ_VAL(s));
    pop();
}

static void renderStreamNode(Value nodeVal, ObjList* chunks) {
    if (IS_STRING(nodeVal)) {
        appendStreamChunk(chunks, objStringChars(AS_STRING(nodeVal)));
        return;
    }

    if (IS_INT(nodeVal) || IS_FLOAT(nodeVal) || IS_BOOL(nodeVal)) {
        char buf[64];
        if (IS_INT(nodeVal)) snprintf(buf, sizeof(buf), "%lld", (long long)AS_INT(nodeVal));
        else if (IS_FLOAT(nodeVal)) snprintf(buf, sizeof(buf), "%g", AS_FLOAT(nodeVal));
        else snprintf(buf, sizeof(buf), "%s", AS_BOOL(nodeVal) ? "true" : "false");
        appendStreamChunk(chunks, buf);
        return;
    }

    if (!IS_DICT(nodeVal)) return;

    ObjDict* nodeDict = AS_DICT(nodeVal);
    Value typeVal = NONE_VAL;
    Value propsVal = NONE_VAL;
    dictGet(nodeDict, OBJ_VAL(copyString("type", 4)), &typeVal);
    dictGet(nodeDict, OBJ_VAL(copyString("props", 5)), &propsVal);

    if (IS_STRING(typeVal)) {
        const char* tagName = objStringChars(AS_STRING(typeVal));

        // Suspense Boundary Handling
        if (strcmp(tagName, "Suspense") == 0) {
            char boundaryId[64];
            snprintf(boundaryId, sizeof(boundaryId), "suspense-%u", ++suspenseCounter);

            Value fallbackVal = NONE_VAL;
            Value childrenVal = NONE_VAL;
            if (IS_DICT(propsVal)) {
                dictGet(AS_DICT(propsVal), OBJ_VAL(copyString("fallback", 8)), &fallbackVal);
                dictGet(AS_DICT(propsVal), OBJ_VAL(copyString("children", 8)), &childrenVal);
            }

            // 1. Flush fallback placeholder shell
            char fallbackOpen[256];
            snprintf(fallbackOpen, sizeof(fallbackOpen), "<div id=\"%s\" data-suspense=\"pending\">", boundaryId);
            appendStreamChunk(chunks, fallbackOpen);

            if (!IS_NONE(fallbackVal)) {
                Value fbArg[1] = { fallbackVal };
                Value fbHtml = reactRenderToStringNative(1, fbArg);
                if (IS_STRING(fbHtml)) appendStreamChunk(chunks, objStringChars(AS_STRING(fbHtml)));
            }
            appendStreamChunk(chunks, "</div>");

            // 2. Stream resolved content template & swap script
            char tmplOpen[256];
            snprintf(tmplOpen, sizeof(tmplOpen), "<template id=\"%s-content\">", boundaryId);
            appendStreamChunk(chunks, tmplOpen);

            if (!IS_NONE(childrenVal)) {
                if (IS_LIST(childrenVal)) {
                    ObjList* list = AS_LIST(childrenVal);
                    for (int i = 0; i < list->items.count; i++) {
                        renderStreamNode(list->items.values[i], chunks);
                    }
                } else {
                    renderStreamNode(childrenVal, chunks);
                }
            }

            char swapScript[512];
            snprintf(swapScript, sizeof(swapScript),
                     "</template><script>(function(){"
                     "function $RUDY_RESOLVE_SUSPENSE(id){"
                     "var p=document.getElementById(id);"
                     "var c=document.getElementById(id+'-content');"
                     "if(p&&c){p.innerHTML=c.innerHTML;p.setAttribute('data-suspense','resolved');}"
                     "}"
                     "$RUDY_RESOLVE_SUSPENSE('%s');"
                     "})();</script>",
                     boundaryId);
            appendStreamChunk(chunks, swapScript);
            return;
        }

        // Standard HTML Tag Streaming
        char openTag[512];
        snprintf(openTag, sizeof(openTag), "<%s", tagName);
        appendStreamChunk(chunks, openTag);

        // Render attributes
        if (IS_DICT(propsVal)) {
            ObjDict* pDict = AS_DICT(propsVal);
            for (int i = 0; i < pDict->capacity; i++) {
                if (pDict->entries[i].isOccupied && !pDict->entries[i].isTombstone) {
                    Value k = pDict->entries[i].key;
                    Value v = pDict->entries[i].value;
                    if (!IS_STRING(k)) continue;
                    const char* propName = objStringChars(AS_STRING(k));
                    if (strcmp(propName, "children") == 0) continue;
                    if (strcmp(propName, "fallback") == 0) continue;

                    char attrBuf[512];
                    if (IS_STRING(v)) {
                        snprintf(attrBuf, sizeof(attrBuf), " %s=\"%s\"", propName, objStringChars(AS_STRING(v)));
                    } else if (IS_INT(v)) {
                        snprintf(attrBuf, sizeof(attrBuf), " %s=\"%lld\"", propName, (long long)AS_INT(v));
                    } else if (IS_BOOL(v) && AS_BOOL(v)) {
                        snprintf(attrBuf, sizeof(attrBuf), " %s", propName);
                    } else {
                        continue;
                    }
                    appendStreamChunk(chunks, attrBuf);
                }
            }
        }
        appendStreamChunk(chunks, ">");

        // Render children
        Value chVal = NONE_VAL;
        dictGet(nodeDict, OBJ_VAL(copyString("children", 8)), &chVal);
        if (IS_NONE(chVal) && IS_DICT(propsVal)) {
            dictGet(AS_DICT(propsVal), OBJ_VAL(copyString("children", 8)), &chVal);
        }

        if (!IS_NONE(chVal)) {
            if (IS_LIST(chVal)) {
                ObjList* list = AS_LIST(chVal);
                for (int i = 0; i < list->items.count; i++) {
                    renderStreamNode(list->items.values[i], chunks);
                }
            } else {
                renderStreamNode(chVal, chunks);
            }
        }

        char closeTag[128];
        snprintf(closeTag, sizeof(closeTag), "</%s>", tagName);
        appendStreamChunk(chunks, closeTag);
    } else if (IS_CLOSURE(typeVal) || IS_FUNCTION(typeVal) || IS_NATIVE(typeVal)) {
        Value rendered = callRudyFunction(typeVal, 1, &propsVal);
        renderStreamNode(rendered, chunks);
    }
}

Value reactRenderToStreamNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("react.render_to_stream requires a root VNode.");
        return NONE_VAL;
    }

    ObjList* chunks = newList();
    push(OBJ_VAL(chunks));

    renderStreamNode(args[0], chunks);

    pop(); // chunks
    return OBJ_VAL(chunks);
}

// -----------------------------------------------------------------------------
// 3. Document Head & Metadata Hoisting
// -----------------------------------------------------------------------------

Value reactCreateHeadNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("react.create_head requires a metadata dictionary.");
        return NONE_VAL;
    }

    ObjDict* meta = AS_DICT(args[0]);
    activeHeadBuffer[0] = '\0';
    size_t offset = 0;

    Value titleVal;
    if (dictGet(meta, OBJ_VAL(copyString("title", 5)), &titleVal) && IS_STRING(titleVal)) {
        offset += (size_t)snprintf(activeHeadBuffer + offset, sizeof(activeHeadBuffer) - offset,
                                   "  <title>%s</title>\n", objStringChars(AS_STRING(titleVal)));
    }

    Value metaList;
    if (dictGet(meta, OBJ_VAL(copyString("meta", 4)), &metaList) && IS_LIST(metaList)) {
        ObjList* list = AS_LIST(metaList);
        for (int i = 0; i < list->items.count && offset + 256 < sizeof(activeHeadBuffer); i++) {
            Value item = list->items.values[i];
            if (!IS_DICT(item)) continue;
            ObjDict* mDict = AS_DICT(item);
            Value nameVal = NONE_VAL;
            Value propVal = NONE_VAL;
            Value contVal = NONE_VAL;
            dictGet(mDict, OBJ_VAL(copyString("name", 4)), &nameVal);
            dictGet(mDict, OBJ_VAL(copyString("property", 8)), &propVal);
            dictGet(mDict, OBJ_VAL(copyString("content", 7)), &contVal);

            if (IS_STRING(nameVal) && IS_STRING(contVal)) {
                offset += (size_t)snprintf(activeHeadBuffer + offset, sizeof(activeHeadBuffer) - offset,
                                           "  <meta name=\"%s\" content=\"%s\" />\n",
                                           objStringChars(AS_STRING(nameVal)), objStringChars(AS_STRING(contVal)));
            } else if (IS_STRING(propVal) && IS_STRING(contVal)) {
                offset += (size_t)snprintf(activeHeadBuffer + offset, sizeof(activeHeadBuffer) - offset,
                                           "  <meta property=\"%s\" content=\"%s\" />\n",
                                           objStringChars(AS_STRING(propVal)), objStringChars(AS_STRING(contVal)));
            }
        }
    }

    return OBJ_VAL(copyString(activeHeadBuffer, (int)strlen(activeHeadBuffer)));
}

Value reactGetHeadTagsNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString(activeHeadBuffer, (int)strlen(activeHeadBuffer)));
}

// -----------------------------------------------------------------------------
// Module Registration
// -----------------------------------------------------------------------------

void registerReactServerActions(ObjModule* reactMod) {
    ensureRegistryInit();
    defineNativeInTable(&reactMod->globals, "server_action", reactServerActionNative, -1);
    defineNativeInTable(&reactMod->globals, "serverAction", reactServerActionNative, -1);
    defineNativeInTable(&reactMod->globals, "dispatch_action", reactDispatchActionNative, -1);
    defineNativeInTable(&reactMod->globals, "dispatchAction", reactDispatchActionNative, -1);
    defineNativeInTable(&reactMod->globals, "suspense", reactSuspenseNative, -1);
    defineNativeInTable(&reactMod->globals, "Suspense", reactSuspenseNative, -1);
    defineNativeInTable(&reactMod->globals, "render_to_stream", reactRenderToStreamNative, 1);
    defineNativeInTable(&reactMod->globals, "renderToStream", reactRenderToStreamNative, 1);
    defineNativeInTable(&reactMod->globals, "create_head", reactCreateHeadNative, 1);
    defineNativeInTable(&reactMod->globals, "createHead", reactCreateHeadNative, 1);
    defineNativeInTable(&reactMod->globals, "get_head_tags", reactGetHeadTagsNative, 0);
    defineNativeInTable(&reactMod->globals, "getHeadTags", reactGetHeadTagsNative, 0);
}
