#ifndef RUDY_QUICKJS_INTERNAL_H
#define RUDY_QUICKJS_INTERNAL_H

#include "rudy/quickjs_bridge.h"
#include "rudy/node_compat.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/value.h"
#include "rudy/vm.h"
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
