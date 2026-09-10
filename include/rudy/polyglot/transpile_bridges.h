#ifndef RUDY_TRANSPILE_BRIDGES_H
#define RUDY_TRANSPILE_BRIDGES_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Multi-Source Code Transpilers for RudyLang (py2rdy, ts2rdy, lua2rdy)
char* transpilePythonToRudy(const char* pythonCode);
char* transpileJsToRudy(const char* jsCode);
char* transpileLuaToRudy(const char* luaCode);

Value transpilePy2RdyNative(int argCount, Value* args);
Value transpileJs2RdyNative(int argCount, Value* args);
Value transpileLua2RdyNative(int argCount, Value* args);
Value transpileConvertNative(int argCount, Value* args);

#endif // RUDY_TRANSPILE_BRIDGES_H
