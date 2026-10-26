// =============================================================================
// react_hydration.c — Client Hydration & React 19 Isomorphic Hooks Runtime
// =============================================================================
// Connects Server-Side Rendering (SSR) with Client Hydration, producing complete
// isomorphic web pages ready for instant interactive mounting in web browsers.
// =============================================================================

#include "rudy/web/react_hydration.h"
#include "rudy/web/react_engine.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/polyglot/quickjs_bridge.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static Value mockSetterNative(int argCount, Value* args) {
    if (argCount >= 1) return args[0];
    return NONE_VAL;
}

static Value mockDispatchNative(int argCount, Value* args) {
    if (argCount >= 1) return args[0];
    return NONE_VAL;
}

Value reactUseStateNative(int argCount, Value* args) {
    Value initVal = (argCount >= 1) ? args[0] : NONE_VAL;

    ObjList* pair = newList();
    push(OBJ_VAL(pair));

    listAppend(pair, initVal);

    ObjNative* setter = newNative(mockSetterNative, "setState", 1);
    push(OBJ_VAL(setter));
    listAppend(pair, OBJ_VAL(setter));
    pop(); // setter

    pop(); // pair
    return OBJ_VAL(pair);
}

Value reactUseReducerNative(int argCount, Value* args) {
    Value initVal = (argCount >= 2) ? args[1] : ((argCount >= 1) ? args[0] : NONE_VAL);

    ObjList* pair = newList();
    push(OBJ_VAL(pair));

    listAppend(pair, initVal);

    ObjNative* dispatch = newNative(mockDispatchNative, "dispatch", 1);
    push(OBJ_VAL(dispatch));
    listAppend(pair, OBJ_VAL(dispatch));
    pop(); // dispatch

    pop(); // pair
    return OBJ_VAL(pair);
}

Value reactUseEffectNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    // Server-side no-op during SSR
    return NONE_VAL;
}

Value reactUseContextNative(int argCount, Value* args) {
    if (argCount >= 1) {
        if (IS_DICT(args[0])) {
            Value curVal;
            if (dictGet(AS_DICT(args[0]), OBJ_VAL(copyString("_currentValue", 13)), &curVal)) {
                return curVal;
            }
        }
        return args[0];
    }
    return NONE_VAL;
}

Value reactUseRefNative(int argCount, Value* args) {
    Value initVal = (argCount >= 1) ? args[0] : NONE_VAL;
    ObjDict* ref = newDict();
    push(OBJ_VAL(ref));
    dictSet(ref, OBJ_VAL(copyString("current", 7)), initVal);
    pop();
    return OBJ_VAL(ref);
}

Value reactUseMemoNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    if (IS_CLOSURE(args[0]) || IS_FUNCTION(args[0]) || IS_NATIVE(args[0])) {
        return callRudyFunction(args[0], 0, NULL);
    }
    return args[0];
}

Value reactUseCallbackNative(int argCount, Value* args) {
    if (argCount >= 1) return args[0];
    return NONE_VAL;
}

Value reactCreateContextNative(int argCount, Value* args) {
    Value defVal = (argCount >= 1) ? args[0] : NONE_VAL;
    ObjDict* ctx = newDict();
    push(OBJ_VAL(ctx));
    dictSetByCString(ctx, "$$typeof", OBJ_VAL(copyString("Symbol(react.context)", 21)));
    dictSet(ctx, OBJ_VAL(copyString("_currentValue", 13)), defVal);
    pop();
    return OBJ_VAL(ctx);
}

Value reactMemoNative(int argCount, Value* args) {
    if (argCount >= 1) return args[0];
    return NONE_VAL;
}

Value reactLoadBundleNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("react.load_bundle requires a file path string.");
        return NONE_VAL;
    }
    const char* filePath = objStringChars(AS_STRING(args[0]));
    QuickJSRuntime* qrt = qjsGetDefaultRuntime();
    if (!qrt) {
        runtimeError("Embedded QuickJS runtime unavailable.");
        return NONE_VAL;
    }
    return qjsEvalFile(qrt, filePath);
}

Value reactHydratePageNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("react.hydrate_page requires at least a root component or VNode.");
        return NONE_VAL;
    }

    Value rootVal = args[0];
    Value propsVal = (argCount >= 2 && IS_DICT(args[1])) ? args[1] : OBJ_VAL(newDict());
    const char* bundleUrl = (argCount >= 3 && IS_STRING(args[2])) ? objStringChars(AS_STRING(args[2])) : "/dist/app.bundle.js";
    const char* title = (argCount >= 4 && IS_STRING(args[3])) ? objStringChars(AS_STRING(args[3])) : "Rudy Fullstack React Application";

    // 1. Generate SSR HTML
    Value ssrArgs[1] = { rootVal };
    Value htmlVal = reactRenderToStringNative(1, ssrArgs);
    push(htmlVal); /* T32: root across qjsStringify/bootstrap GC */
    const char* ssrHtml = IS_STRING(htmlVal) ? objStringChars(AS_STRING(htmlVal)) : "";

    // 2. Serialize initial props to JSON
    QuickJSRuntime* qrt = qjsGetDefaultRuntime();
    Value jsonPropsVal = qjsStringify(qrt, propsVal, 0);
    push(jsonPropsVal); /* T32 */
    const char* jsonProps = IS_STRING(jsonPropsVal) ? objStringChars(AS_STRING(jsonPropsVal)) : "{}";

    // 3. Assemble complete HTML5 isomorphic document
    size_t cap = strlen(title) + strlen(ssrHtml) + strlen(jsonProps) + strlen(bundleUrl) + 1024;
    char* doc = (char*)malloc(cap);
    if (!doc) {
        pop(); pop(); /* T32: jsonPropsVal, htmlVal */
        runtimeError("Out of memory allocating hydration document buffer.");
        return NONE_VAL;
    }

    snprintf(doc, cap,
        "<!DOCTYPE html>\n"
        "<html lang=\"id\">\n"
        "<head>\n"
        "  <meta charset=\"UTF-8\" />\n"
        "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
        "  <title>%s</title>\n"
        "</head>\n"
        "<body>\n"
        "  <div id=\"root\">%s</div>\n"
        "  <script id=\"__RUDY_PROPS__\" type=\"application/json\">%s</script>\n"
        "  <script type=\"module\">\n"
        "    import React from '%s';\n"
        "    import ReactDOM from '%s';\n"
        "    const props = JSON.parse(document.getElementById('__RUDY_PROPS__').textContent);\n"
        "    if (ReactDOM.hydrateRoot) {\n"
        "      ReactDOM.hydrateRoot(document.getElementById('root'), React.createElement(App, props));\n"
        "    }\n"
        "  </script>\n"
        "</body>\n"
        "</html>",
        title, ssrHtml, jsonProps, bundleUrl, bundleUrl);

    pop(); pop(); /* T32: jsonPropsVal, htmlVal */
    ObjString* res = takeString(doc, (int)strlen(doc));
    return OBJ_VAL(res);
}

void registerReactHydration(ObjModule* reactMod) {
    defineNativeInTable(&reactMod->globals, "hydrate_page", reactHydratePageNative, -1);
    defineNativeInTable(&reactMod->globals, "hydratePage", reactHydratePageNative, -1);
    defineNativeInTable(&reactMod->globals, "load_bundle", reactLoadBundleNative, 1);
    defineNativeInTable(&reactMod->globals, "loadBundle", reactLoadBundleNative, 1);
    defineNativeInTable(&reactMod->globals, "use_state", reactUseStateNative, -1);
    defineNativeInTable(&reactMod->globals, "useState", reactUseStateNative, -1);
    defineNativeInTable(&reactMod->globals, "use_reducer", reactUseReducerNative, -1);
    defineNativeInTable(&reactMod->globals, "useReducer", reactUseReducerNative, -1);
    defineNativeInTable(&reactMod->globals, "use_effect", reactUseEffectNative, -1);
    defineNativeInTable(&reactMod->globals, "useEffect", reactUseEffectNative, -1);
    defineNativeInTable(&reactMod->globals, "use_context", reactUseContextNative, -1);
    defineNativeInTable(&reactMod->globals, "useContext", reactUseContextNative, -1);
    defineNativeInTable(&reactMod->globals, "use_ref", reactUseRefNative, -1);
    defineNativeInTable(&reactMod->globals, "useRef", reactUseRefNative, -1);
    defineNativeInTable(&reactMod->globals, "use_memo", reactUseMemoNative, -1);
    defineNativeInTable(&reactMod->globals, "useMemo", reactUseMemoNative, -1);
    defineNativeInTable(&reactMod->globals, "use_callback", reactUseCallbackNative, -1);
    defineNativeInTable(&reactMod->globals, "useCallback", reactUseCallbackNative, -1);
    defineNativeInTable(&reactMod->globals, "create_context", reactCreateContextNative, -1);
    defineNativeInTable(&reactMod->globals, "createContext", reactCreateContextNative, -1);
    defineNativeInTable(&reactMod->globals, "memo", reactMemoNative, 1);
}
