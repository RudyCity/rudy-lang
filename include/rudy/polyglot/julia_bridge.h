#ifndef RUDY_JULIA_BRIDGE_H
#define RUDY_JULIA_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Julia Scientific Computing Bridge for RudyLang
Value juliaIsAvailableNative(int argCount, Value* args);
Value juliaVersionNative(int argCount, Value* args);
Value juliaEvalNative(int argCount, Value* args);
Value juliaExecNative(int argCount, Value* args);
Value juliaCallNative(int argCount, Value* args);
Value juliaArrayNative(int argCount, Value* args);

#endif // RUDY_JULIA_BRIDGE_H
