#ifndef RUDY_LUA_BRIDGE_H
#define RUDY_LUA_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Lua Engine & Bridge for RudyLang
Value luaIsAvailableNative(int argCount, Value* args);
Value luaVersionNative(int argCount, Value* args);
Value luaNewStateNative(int argCount, Value* args);
Value luaEvalNative(int argCount, Value* args);
Value luaExecNative(int argCount, Value* args);
Value luaCallNative(int argCount, Value* args);
Value luaSetGlobalNative(int argCount, Value* args);
Value luaGetGlobalNative(int argCount, Value* args);
Value luaTableToDictNative(int argCount, Value* args);

#endif // RUDY_LUA_BRIDGE_H
