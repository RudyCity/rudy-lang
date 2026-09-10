#ifndef RUDY_QUICKJS_INTERNAL_H
#define RUDY_QUICKJS_INTERNAL_H

#include "rudy/polyglot/quickjs_bridge.h"
#include "rudy/polyglot/node_compat.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "quickjs.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct QuickJSRuntime {
    JSRuntime* rt;
    JSContext* ctx;
    char lastError[2048];
    bool initialized;
    bool nodeEnvBootstrapped;
};

void initContextIntrinsics(JSContext* ctx);
void qjsFormatError(JSContext* ctx, JSValue exception, char* buf, size_t buflen);
Value qjsValueToRudy(JSContext* ctx, JSValue val);
JSValue rudyValueToQjs(JSContext* ctx, Value val);
JSValue jsNodeRequire(JSContext* ctx, JSValueConst this_val, int argc, JSValueConst* argv);

#endif // RUDY_QUICKJS_INTERNAL_H
