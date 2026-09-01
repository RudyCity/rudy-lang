#include "rudy/web_framework.h"
#include "rudy/builtin.h"
#include "rudy/http_server.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void initWebFramework(void) {
    // Initialization hook
}

void freeWebFramework(void) {
    // Cleanup hook
}

static Value webJsonNative(int argc, Value* args) {
    if (argc < 1) return NONE_VAL;
    ObjDict* res = newDict();
    push(OBJ_VAL(res));

    dictSet(res, OBJ_VAL(copyString("status", 6)), INT_VAL((argc >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : 200));
    dictSet(res, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("application/json", 16)));
    dictSet(res, OBJ_VAL(copyString("data", 4)), args[0]);

    return pop();
}

static Value webHtmlNative(int argc, Value* args) {
    if (argc < 1) return NONE_VAL;
    ObjDict* res = newDict();
    push(OBJ_VAL(res));

    dictSet(res, OBJ_VAL(copyString("status", 6)), INT_VAL((argc >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : 200));
    dictSet(res, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("text/html; charset=utf-8", 24)));
    dictSet(res, OBJ_VAL(copyString("body", 4)), args[0]);

    return pop();
}

static Value webTextNative(int argc, Value* args) {
    if (argc < 1) return NONE_VAL;
    ObjDict* res = newDict();
    push(OBJ_VAL(res));

    dictSet(res, OBJ_VAL(copyString("status", 6)), INT_VAL((argc >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : 200));
    dictSet(res, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("text/plain", 10)));
    dictSet(res, OBJ_VAL(copyString("body", 4)), args[0]);

    return pop();
}

static Value webRedirectNative(int argc, Value* args) {
    if (argc < 1) return NONE_VAL;
    ObjDict* res = newDict();
    push(OBJ_VAL(res));

    dictSet(res, OBJ_VAL(copyString("status", 6)), INT_VAL((argc >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : 302));
    dictSet(res, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("redirect", 8)));
    dictSet(res, OBJ_VAL(copyString("location", 8)), args[0]);

    return pop();
}

static Value webCorsNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* middleware = newDict();
    push(OBJ_VAL(middleware));

    dictSet(middleware, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("cors", 4)));
    dictSet(middleware, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));
    dictSet(middleware, OBJ_VAL(copyString("headers", 7)), OBJ_VAL(copyString("Access-Control-Allow-Origin: *", 30)));

    return pop();
}

static Value webLoggerNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* middleware = newDict();
    push(OBJ_VAL(middleware));

    dictSet(middleware, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("logger", 6)));
    dictSet(middleware, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));

    return pop();
}

static Value webAppNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* app = newDict();
    push(OBJ_VAL(app));

    dictSet(app, OBJ_VAL(copyString("routes", 6)), OBJ_VAL(newDict()));
    dictSet(app, OBJ_VAL(copyString("middlewares", 11)), OBJ_VAL(newList()));
    dictSet(app, OBJ_VAL(copyString("port", 4)), INT_VAL(8080));
    dictSet(app, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("RudyWebApp", 10)));

    return pop();
}

Value createWebModule(void) {
    ObjDict* mod = newDict();
    push(OBJ_VAL(mod));

    dictSet(mod, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("web", 3)));
    dictSet(mod, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));

    ObjModule* m = getOrCreateModule("web");
    tableSet(&m->globals, copyString("name", 4), OBJ_VAL(copyString("web", 3)));
    tableSet(&m->globals, copyString("version", 7), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
    defineNativeInTable(&m->globals, "App", webAppNative, 0);
    defineNativeInTable(&m->globals, "json", webJsonNative, -1);
    defineNativeInTable(&m->globals, "html", webHtmlNative, -1);
    defineNativeInTable(&m->globals, "text", webTextNative, -1);
    defineNativeInTable(&m->globals, "redirect", webRedirectNative, -1);
    defineNativeInTable(&m->globals, "cors", webCorsNative, 0);
    defineNativeInTable(&m->globals, "logger", webLoggerNative, 0);

    return pop();
}
