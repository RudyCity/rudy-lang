#ifndef RUDY_PHP_BRIDGE_H
#define RUDY_PHP_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// PHP Script & Template Rendering Engine for RudyLang
Value phpIsAvailableNative(int argCount, Value* args);
Value phpVersionNative(int argCount, Value* args);
Value phpEvalNative(int argCount, Value* args);
Value phpExecNative(int argCount, Value* args);
Value phpRenderNative(int argCount, Value* args);
Value phpCallNative(int argCount, Value* args);

#endif // RUDY_PHP_BRIDGE_H
