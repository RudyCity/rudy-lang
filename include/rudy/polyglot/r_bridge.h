#ifndef RUDY_R_BRIDGE_H
#define RUDY_R_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// R Statistics & Vector Computing Engine for RudyLang
Value rIsAvailableNative(int argCount, Value* args);
Value rVersionNative(int argCount, Value* args);
Value rEvalNative(int argCount, Value* args);
Value rExecNative(int argCount, Value* args);
Value rCallNative(int argCount, Value* args);
Value rVectorNative(int argCount, Value* args);
Value rSummaryNative(int argCount, Value* args);

#endif // RUDY_R_BRIDGE_H
