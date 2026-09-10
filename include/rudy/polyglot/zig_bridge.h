#ifndef RUDY_ZIG_BRIDGE_H
#define RUDY_ZIG_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Zig Toolchain & Native C/Zig JIT Bridge for RudyLang
Value zigIsAvailableNative(int argCount, Value* args);
Value zigVersionNative(int argCount, Value* args);
Value zigCompileNative(int argCount, Value* args);
Value zigRunNative(int argCount, Value* args);
Value zigEvalCNative(int argCount, Value* args);
Value zigBuildLibNative(int argCount, Value* args);

#endif // RUDY_ZIG_BRIDGE_H
