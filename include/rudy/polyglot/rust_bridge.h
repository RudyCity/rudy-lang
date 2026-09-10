#ifndef RUDY_RUST_BRIDGE_H
#define RUDY_RUST_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Rust C-ABI Dynamic Library Loader & Bridge for RudyLang
Value rustIsAvailableNative(int argCount, Value* args);
Value rustVersionNative(int argCount, Value* args);
Value rustLoadLibNative(int argCount, Value* args);
Value rustCallNative(int argCount, Value* args);
Value rustBuildCrateNative(int argCount, Value* args);
Value rustAllocBufferNative(int argCount, Value* args);
Value rustFreeBufferNative(int argCount, Value* args);

#endif // RUDY_RUST_BRIDGE_H
