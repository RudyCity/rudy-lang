#ifndef _WIN32
#include <strings.h>
#define _stricmp(a, b) strcasecmp((a), (b))
#endif
// =============================================================================
// react_engine.c — Rudy Native React Engine & Fullstack Unified AI Bridge
// =============================================================================
// Enables Server-Side Rendering (SSR) of React components directly inside the
// Rudy process without external Node.js dependencies via embedded QuickJS-NG.
// Provides end-to-end route integrity validation (missing 404 detection)
// and unified training dataset export for custom AI fine-tuning.
// =============================================================================

#include "rudy/web/react_engine.h"
#include "rudy/web/react_hydration.h"
#include "rudy/web/react_server_actions.h"
#include "rudy/web/react_reconciler.h"
#include "rudy/tooling/audit_auto_heal.h"
#include "rudy/ai/ai_fullstack_trainer.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/polyglot/quickjs_bridge.h"
#include "rudy/polyglot/js_engine.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Helper to create interned string
#define rStr copyCString

// Check if an HTML tag is a void (self-closing) element
static bool isVoidHtmlTag(const char* tag) {
    static const char* voidTags[] = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr", NULL
    };
    for (int i = 0; voidTags[i] != NULL; i++) {
        if (strcmp(tag, voidTags[i]) == 0) return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// 1. Virtual DOM Element Creation (react.create_element)
// -----------------------------------------------------------------------------

Value reactCreateElementNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("react.create_element requires at least a tag or component argument.");
        return NONE_VAL;
    }

    Value tagVal = args[0];

    // If tag is a callable component function, execute it directly with props
    if (IS_CLOSURE(tagVal) || IS_FUNCTION(tagVal) || IS_NATIVE(tagVal)) {
        Value propsArg = (argCount >= 2 && IS_DICT(args[1])) ? args[1] : OBJ_VAL(newDict());
        return callRudyFunction(tagVal, 1, &propsArg);
    }

    if (!IS_STRING(tagVal)) {
        runtimeError("react.create_element tag must be a string or a callable component.");
        return NONE_VAL;
    }

    // Prepare props dictionary
    ObjDict* propsDict = NULL;
    if (argCount >= 2 && IS_DICT(args[1])) {
        propsDict = AS_DICT(args[1]);
    } else {
        propsDict = newDict();
    }
    push(OBJ_VAL(propsDict));

    // Prepare children list
    ObjList* childrenList = newList();
    push(OBJ_VAL(childrenList));

    if (argCount >= 3) {
        if (argCount == 3 && IS_LIST(args[2])) {
            ObjList* inputList = AS_LIST(args[2]);
            for (int i = 0; i < inputList->items.count; i++) {
                listAppend(childrenList, inputList->items.values[i]);
            }
        } else {
            for (int i = 2; i < argCount; i++) {
                listAppend(childrenList, args[i]);
            }
        }
    }

    // Build the React element dictionary
    ObjDict* element = newDict();
    push(OBJ_VAL(element));

    dictSetByCString(element, "$$typeof", OBJ_VAL(rStr("Symbol(react.element)"))); /* T32 */
    dictSetByCString(element, "type", tagVal); /* T32 */
    dictSetByCString(element, "props", OBJ_VAL(propsDict)); /* T32 */
    dictSetByCString(element, "children", OBJ_VAL(childrenList)); /* T32 */

    pop(); // element
    pop(); // childrenList
    pop(); // propsDict

    return OBJ_VAL(element);
}

// -----------------------------------------------------------------------------
// 2. HTML String Buffer & Recursive SSR Serializer
// -----------------------------------------------------------------------------

typedef struct {
    char* data;
    size_t length;
    size_t capacity;
} HtmlBuffer;

static void initHtmlBuffer(HtmlBuffer* b) {
    b->capacity = 512;
    b->length = 0;
    b->data = (char*)malloc(b->capacity);
    b->data[0] = '\0';
}

static void appendHtmlString(HtmlBuffer* b, const char* str, size_t len) {
    while (b->length + len + 1 >= b->capacity) {
        b->capacity *= 2;
        b->data = (char*)realloc(b->data, b->capacity);
    }
    memcpy(b->data + b->length, str, len);
    b->length += len;
    b->data[b->length] = '\0';
}

static void appendHtmlEscaped(HtmlBuffer* b, const char* str) {
    while (*str) {
        if (*str == '&') appendHtmlString(b, "&amp;", 5);
        else if (*str == '<') appendHtmlString(b, "&lt;", 4);
        else if (*str == '>') appendHtmlString(b, "&gt;", 4);
        else if (*str == '"') appendHtmlString(b, "&quot;", 6);
        else appendHtmlString(b, str, 1);
        str++;
    }
}

static void renderVNodeToHtml(Value val, HtmlBuffer* buf) {
    if (IS_NONE(val)) return;

    if (IS_STRING(val)) {
        appendHtmlEscaped(buf, objStringChars(AS_STRING(val)));
        return;
    }

    if (IS_INT(val) || IS_FLOAT(val) || IS_BOOL(val)) {
        char* text = valueToStringAlloc(val);
        appendHtmlEscaped(buf, text);
        free(text);
        return;
    }

    if (IS_LIST(val)) {
        ObjList* list = AS_LIST(val);
        for (int i = 0; i < list->items.count; i++) {
            if (i > 0 && (IS_STRING(list->items.values[i]) || IS_NUMBER(list->items.values[i])) &&
                         (IS_STRING(list->items.values[i - 1]) || IS_NUMBER(list->items.values[i - 1]))) {
                appendHtmlString(buf, " ", 1);
            }
            renderVNodeToHtml(list->items.values[i], buf);
        }
        return;
    }

    if (IS_DICT(val)) {
        ObjDict* dict = AS_DICT(val);
        Value typeVal;
        if (!dictGet(dict, OBJ_VAL(rStr("type")), &typeVal)) {
            // Also accept 'tag' key for interoperability with js.eval_jsx
            if (!dictGet(dict, OBJ_VAL(rStr("tag")), &typeVal)) {
                return;
            }
        }

        // Handle functional component stored in VNode
        if (IS_CLOSURE(typeVal) || IS_FUNCTION(typeVal) || IS_NATIVE(typeVal)) {
            Value propsVal = NONE_VAL;
            dictGet(dict, OBJ_VAL(rStr("props")), &propsVal);
            if (IS_DICT(propsVal)) {
                Value childrenVal;
                if (dictGet(dict, OBJ_VAL(rStr("children")), &childrenVal)) {
                    dictSet(AS_DICT(propsVal), OBJ_VAL(rStr("children")), childrenVal);
                }
            }
            Value rendered = callRudyFunction(typeVal, 1, &propsVal);
            renderVNodeToHtml(rendered, buf);
            return;
        }

        if (!IS_STRING(typeVal)) return;
        const char* tag = objStringChars(AS_STRING(typeVal));

        // Check for Fragment (<> ... </>)
        if (strcmp(tag, "Fragment") == 0 || strcmp(tag, "") == 0 || strcmp(tag, "react.fragment") == 0) {
            Value childrenVal;
            if (dictGet(dict, OBJ_VAL(rStr("children")), &childrenVal)) {
                renderVNodeToHtml(childrenVal, buf);
            }
            return;
        }

        // Opening tag: <tag
        appendHtmlString(buf, "<", 1);
        appendHtmlString(buf, tag, strlen(tag));

        // Format attributes / props
        Value propsVal;
        if (dictGet(dict, OBJ_VAL(rStr("props")), &propsVal) && IS_DICT(propsVal)) {
            ObjDict* props = AS_DICT(propsVal);
            for (int i = 0; i < props->capacity; i++) {
                if (props->entries[i].isOccupied && !props->entries[i].isTombstone) {
                    Value k = props->entries[i].key;
                    Value v = props->entries[i].value;
                    if (!IS_STRING(k)) continue;

                    const char* propName = objStringChars(AS_STRING(k));
                    // Ignore internal keys and event handlers
                    if (strcmp(propName, "children") == 0 ||
                        strcmp(propName, "key") == 0 ||
                        strcmp(propName, "ref") == 0 ||
                        (propName[0] == 'o' && propName[1] == 'n')) {
                        continue;
                    }

                    const char* attrName = (strcmp(propName, "className") == 0) ? "class" :
                                          ((strcmp(propName, "htmlFor") == 0) ? "for" : propName);

                    if (IS_BOOL(v)) {
                        if (AS_BOOL(v)) {
                            appendHtmlString(buf, " ", 1);
                            appendHtmlString(buf, attrName, strlen(attrName));
                        }
                    } else if (!IS_NONE(v)) {
                        appendHtmlString(buf, " ", 1);
                        appendHtmlString(buf, attrName, strlen(attrName));
                        appendHtmlString(buf, "=\"", 2);
                        char* vStr = valueToStringAlloc(v);
                        appendHtmlEscaped(buf, vStr);
                        free(vStr);
                        appendHtmlString(buf, "\"", 1);
                    }
                }
            }
        }

        if (isVoidHtmlTag(tag)) {
            appendHtmlString(buf, " />", 3);
            return;
        }

        appendHtmlString(buf, ">", 1);

        // Render children
        Value childrenVal;
        if (dictGet(dict, OBJ_VAL(rStr("children")), &childrenVal)) {
            renderVNodeToHtml(childrenVal, buf);
        }

        // Closing tag: </tag>
        appendHtmlString(buf, "</", 2);
        appendHtmlString(buf, tag, strlen(tag));
        appendHtmlString(buf, ">", 1);
    }
}

Value reactRenderToStringNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("react.render_to_string requires at least 1 argument.");
        return NONE_VAL;
    }

    HtmlBuffer buf;
    initHtmlBuffer(&buf);
    renderVNodeToHtml(args[0], &buf);

    ObjString* res = takeString(buf.data, (int)buf.length);
    return OBJ_VAL(res);
}

Value reactSsrNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("react.ssr requires a JSX or template string.");
        return NONE_VAL;
    }
    return jsSsr(objStringChars(AS_STRING(args[0])));
}

// -----------------------------------------------------------------------------
// 3. Embedded QuickJS React Component Runner (Zero-Node)
// -----------------------------------------------------------------------------

Value reactRenderJsComponentNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("react.render_js_component requires a JavaScript source string.");
        return NONE_VAL;
    }

    const char* jsSource = objStringChars(AS_STRING(args[0]));
    Value propsVal = (argCount >= 2 && IS_DICT(args[1])) ? args[1] : OBJ_VAL(newDict());
    const char* compName = (argCount >= 3 && IS_STRING(args[2])) ? objStringChars(AS_STRING(args[2])) : "App";

    QuickJSRuntime* qrt = qjsGetDefaultRuntime();
    if (!qrt) {
        runtimeError("Failed to initialize embedded QuickJS runtime for React.");
        return NONE_VAL;
    }

    // Bootstrap lightweight React SSR runtime in QuickJS
    const char* reactBootstrap =
        "(function() {\n"
        "    if (!globalThis.React) {\n"
        "        globalThis.React = {\n"
        "            createElement: function(type, props, ...children) {\n"
        "                props = props || {};\n"
        "                const ch = children.flat ? children.flat(Infinity) : children;\n"
        "                return {\n"
        "                    $$typeof: Symbol.for('react.element'),\n"
        "                    type: type,\n"
        "                    props: Object.assign({}, props, {\n"
        "                        children: ch.length === 1 ? ch[0] : (ch.length > 0 ? ch : props.children)\n"
        "                    })\n"
        "                };\n"
        "            },\n"
        "            Fragment: function(p) { return p.children; },\n"
        "            useState: function(init) { return [init, function(){}]; },\n"
        "            useEffect: function(){},\n"
        "            useMemo: function(fn){ return fn(); },\n"
        "            useCallback: function(fn){ return fn; }\n"
        "        };\n"
        "    }\n"
        "    if (!globalThis.ReactDOMServer) {\n"
        "        globalThis.ReactDOMServer = {\n"
        "            renderToString: function(vnode) {\n"
        "                if (vnode === null || vnode === undefined || vnode === false || vnode === true) return '';\n"
        "                if (typeof vnode === 'string' || typeof vnode === 'number') {\n"
        "                    return String(vnode).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');\n"
        "                }\n"
        "                if (Array.isArray(vnode)) return vnode.map(ReactDOMServer.renderToString).join('');\n"
        "                if (typeof vnode.type === 'function') {\n"
        "                    return ReactDOMServer.renderToString(vnode.type(vnode.props || {}));\n"
        "                }\n"
        "                const tag = vnode.type;\n"
        "                const props = vnode.props || {};\n"
        "                let attrs = '';\n"
        "                for (const k in props) {\n"
        "                    if (!props.hasOwnProperty(k)) continue;\n"
        "                    if (k === 'children' || k.startsWith('on')) continue;\n"
        "                    const v = props[k];\n"
        "                    if (v === null || v === undefined || v === false) continue;\n"
        "                    const name = k === 'className' ? 'class' : (k === 'htmlFor' ? 'for' : k);\n"
        "                    if (v === true) attrs += ' ' + name;\n"
        "                    else attrs += ' ' + name + '=\"' + String(v).replace(/\"/g, '&quot;') + '\"';\n"
        "                }\n"
        "                const voids = { img: 1, input: 1, br: 1, hr: 1, meta: 1, link: 1 };\n"
        "                if (voids[tag]) return '<' + tag + attrs + ' />';\n"
        "                const ch = props.children ? ReactDOMServer.renderToString(props.children) : '';\n"
        "                return '<' + tag + attrs + '>' + ch + '</' + tag + '>';\n"
        "            }\n"
        "        };\n"
        "    }\n"
        "})();\n";

    qjsEval(qrt, reactBootstrap, "<react_bootstrap>");

    // Evaluate the user's React component script
    qjsEval(qrt, jsSource, "<react_component>");

    // Serialize props to JSON
    Value propsJsonVal = qjsStringify(qrt, propsVal, 0);
    const char* propsJson = IS_STRING(propsJsonVal) ? objStringChars(AS_STRING(propsJsonVal)) : "{}";

    // Build the render expression
    size_t exprCap = strlen(compName) + strlen(propsJson) + 128;
    char* renderExpr = (char*)malloc(exprCap);
    snprintf(renderExpr, exprCap,
             "ReactDOMServer.renderToString(React.createElement(%s, %s));",
             compName, propsJson);

    Value renderRes = qjsEval(qrt, renderExpr, "<react_render>");
    free(renderExpr);

    return renderRes;
}

// -----------------------------------------------------------------------------
// 4. End-to-End Route Integrity & Missing Endpoint Auditor
// -----------------------------------------------------------------------------

Value reactValidateIntegrityNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("react.validate_integrity requires (backend_routes, frontend_components) lists.");
        return NONE_VAL;
    }

    ObjList* routes = AS_LIST(args[0]);
    ObjList* components = AS_LIST(args[1]);

    ObjList* missingEndpoints = newList();
    push(OBJ_VAL(missingEndpoints));

    ObjList* ghostEndpoints = newList();
    push(OBJ_VAL(ghostEndpoints));

    // Array to track backend route matches
    bool* routeMatched = (bool*)calloc(routes->items.count > 0 ? routes->items.count : 1, sizeof(bool));

    // Audit each frontend component action against backend routes
    for (int c = 0; c < components->items.count; c++) {
        Value compVal = components->items.values[c];
        if (!IS_DICT(compVal)) continue;

        ObjDict* compDict = AS_DICT(compVal);
        Value actionVal = NONE_VAL;
        Value methodVal = NONE_VAL;
        Value nameVal = NONE_VAL;

        dictGet(compDict, OBJ_VAL(rStr("action")), &actionVal);
        if (IS_NONE(actionVal)) dictGet(compDict, OBJ_VAL(rStr("endpoint")), &actionVal);
        dictGet(compDict, OBJ_VAL(rStr("method")), &methodVal);
        dictGet(compDict, OBJ_VAL(rStr("name")), &nameVal);

        if (IS_NONE(actionVal) || !IS_STRING(actionVal)) continue;
        const char* actionStr = objStringChars(AS_STRING(actionVal));
        const char* compMethod = IS_STRING(methodVal) ? objStringChars(AS_STRING(methodVal)) : "POST";

        bool foundExact = false;
        bool foundPath = false;
        for (int r = 0; r < routes->items.count; r++) {
            Value rVal = routes->items.values[r];
            if (!IS_DICT(rVal)) continue;

            ObjDict* rDict = AS_DICT(rVal);
            Value rPathVal = NONE_VAL;
            Value rMethodVal = NONE_VAL;
            dictGet(rDict, OBJ_VAL(rStr("path")), &rPathVal);
            if (IS_NONE(rPathVal)) dictGet(rDict, OBJ_VAL(rStr("url")), &rPathVal);
            dictGet(rDict, OBJ_VAL(rStr("method")), &rMethodVal);

            if (IS_STRING(rPathVal)) {
                const char* rPath = objStringChars(AS_STRING(rPathVal));
                const char* rMethod = IS_STRING(rMethodVal) ? objStringChars(AS_STRING(rMethodVal)) : "GET";

                if (strcmp(actionStr, rPath) == 0) {
                    foundPath = true;
                    if (_stricmp(compMethod, rMethod) == 0) {
                        foundExact = true;
                        routeMatched[r] = true;
                        break;
                    }
                }
            }
        }

        if (!foundExact) {
            ObjDict* missingItem = newDict();
            push(OBJ_VAL(missingItem));
            dictSetByCString(missingItem, "component", nameVal); /* T32 */
            dictSetByCString(missingItem, "endpoint", actionVal); /* T32 */
            dictSetByCString(missingItem, "method", methodVal); /* T32 */
            if (foundPath) {
                dictSetByCString(missingItem, "status", OBJ_VAL(rStr("METHOD_MISMATCH_405"))); /* T32 */
            } else {
                dictSetByCString(missingItem, "status", OBJ_VAL(rStr("DISCONNECTED_404"))); /* T32 */
            }
            listAppend(missingEndpoints, OBJ_VAL(missingItem));
            pop(); // missingItem
        }
    }

    // Check for ghost routes (backend routes not consumed by frontend)
    for (int r = 0; r < routes->items.count; r++) {
        if (!routeMatched[r]) {
            listAppend(ghostEndpoints, routes->items.values[r]);
        }
    }
    free(routeMatched);

    ObjDict* result = newDict();
    push(OBJ_VAL(result));

    bool passed = (missingEndpoints->items.count == 0);
    int connectedCount = components->items.count - missingEndpoints->items.count;
    if (connectedCount < 0) connectedCount = 0;
    dictSetByCString(result, "passed", BOOL_VAL(passed)); /* T32 */
    dictSetByCString(result, "status", OBJ_VAL(rStr(passed ? "PASSED" : "ANOMALIES_FOUND"))); /* T32 */
    dictSetByCString(result, "total_routes", INT_VAL(routes->items.count)); /* T32 */
    dictSetByCString(result, "total_components", INT_VAL(components->items.count)); /* T32 */
    dictSetByCString(result, "connected_count", INT_VAL(connectedCount)); /* T32 */
    dictSetByCString(result, "missing_endpoints", OBJ_VAL(missingEndpoints)); /* T32 */
    dictSetByCString(result, "ghost_endpoints", OBJ_VAL(ghostEndpoints)); /* T32 */

    pop(); // result
    pop(); // ghostEndpoints
    pop(); // missingEndpoints

    return OBJ_VAL(result);
}

// -----------------------------------------------------------------------------
// 5. Unified Fullstack AI Training Dataset Exporter
// -----------------------------------------------------------------------------

Value reactExportForAiNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("react.export_for_ai requires (backend_routes, frontend_components) lists.");
        return NONE_VAL;
    }

    Value routesVal = args[0];
    Value componentsVal = args[1];
    Value metaVal = (argCount >= 3 && IS_DICT(args[2])) ? args[2] : OBJ_VAL(newDict());

    ObjDict* exportObj = newDict();
    push(OBJ_VAL(exportObj));

    dictSetByCString(exportObj, "schema", OBJ_VAL(rStr("rudy.unified.fullstack.ai.v1"))); /* T32 */
    dictSetByCString(exportObj, "runtime", OBJ_VAL(rStr("Rudy Native C11 + QuickJS React SSR (Zero-Node)"))); /* T32 */
    dictSetByCString(exportObj, "version", OBJ_VAL(rStr(RUDY_VERSION))); /* T32 */
    dictSetByCString(exportObj, "metadata", metaVal); /* T32 */
    dictSetByCString(exportObj, "backend_routes", routesVal); /* T32 */
    dictSetByCString(exportObj, "frontend_components", componentsVal); /* T32 */

    // Run integrity audit for the export
    Value integrity = reactValidateIntegrityNative(2, args);
    push(integrity);
    dictSetByCString(exportObj, "integrity_audit", integrity); /* T32 */
    pop(); // integrity

    // Generate prompt-completion fine-tuning pairs
    ObjList* pairs = newList();
    push(OBJ_VAL(pairs));

    ObjList* compList = AS_LIST(componentsVal);
    for (int i = 0; i < compList->items.count; i++) {
        Value cVal = compList->items.values[i];
        if (!IS_DICT(cVal)) continue;

        ObjDict* cDict = AS_DICT(cVal);
        Value nameVal = NONE_VAL;
        Value actVal = NONE_VAL;
        dictGet(cDict, OBJ_VAL(rStr("name")), &nameVal);
        dictGet(cDict, OBJ_VAL(rStr("action")), &actVal);

        if (IS_STRING(nameVal) && IS_STRING(actVal)) {
            char promptBuf[256];
            snprintf(promptBuf, sizeof(promptBuf),
                     "Generate fullstack Rudy endpoint and matching React component for '%s' linked to '%s'",
                     objStringChars(AS_STRING(nameVal)), objStringChars(AS_STRING(actVal)));

            ObjDict* pair = newDict();
            push(OBJ_VAL(pair));
            dictSetByCString(pair, "prompt", OBJ_VAL(rStr(promptBuf))); /* T32 */
            dictSetByCString(pair, "component", cVal); /* T32 */
            listAppend(pairs, OBJ_VAL(pair));
            pop(); // pair
        }
    }

    dictSetByCString(exportObj, "ai_training_pairs", OBJ_VAL(pairs)); /* T32 */
    pop(); // pairs

    // Stringify to JSON
    QuickJSRuntime* qrt = qjsGetDefaultRuntime();
    Value jsonStr = qjsStringify(qrt, OBJ_VAL(exportObj), 2);
    pop(); // exportObj

    return jsonStr;
}

// -----------------------------------------------------------------------------
// 6. Module Version
// -----------------------------------------------------------------------------

Value reactVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(rStr("19.0.0 (Rudy Native React SSR Engine v" RUDY_VERSION " via QuickJS-NG)"));
}

// -----------------------------------------------------------------------------
// 7. Module Registration
// -----------------------------------------------------------------------------

void registerBuiltinReact(void) {
    ObjModule* reactMod = getOrCreateModule("react");

    defineNativeInTable(&reactMod->globals, "create_element", reactCreateElementNative, -1);
    defineNativeInTable(&reactMod->globals, "createElement", reactCreateElementNative, -1);
    defineNativeInTable(&reactMod->globals, "render_to_string", reactRenderToStringNative, 1);
    defineNativeInTable(&reactMod->globals, "renderToString", reactRenderToStringNative, 1);
    defineNativeInTable(&reactMod->globals, "ssr", reactSsrNative, 1);
    defineNativeInTable(&reactMod->globals, "render_js_component", reactRenderJsComponentNative, -1);
    defineNativeInTable(&reactMod->globals, "validate_integrity", reactValidateIntegrityNative, 2);
    defineNativeInTable(&reactMod->globals, "export_for_ai", reactExportForAiNative, -1);
    defineNativeInTable(&reactMod->globals, "version", reactVersionNative, 0);

    registerReactHydration(reactMod);
    registerReactServerActions(reactMod);
    registerReactReconciler(reactMod);
    registerAuditAutoHeal(reactMod);
    registerFullstackAiTrainer(reactMod);
}
