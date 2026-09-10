#ifndef RUDY_SHELL_BRIDGE_H
#define RUDY_SHELL_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// POSIX Shell / Bash Command Pipeline & Nim Engine for RudyLang
Value shellIsAvailableNative(int argCount, Value* args);
Value shellVersionNative(int argCount, Value* args);
Value shellRunNative(int argCount, Value* args);
Value shellPipeNative(int argCount, Value* args);
Value shellWhichNative(int argCount, Value* args);

Value nimIsAvailableNative(int argCount, Value* args);
Value nimVersionNative(int argCount, Value* args);
Value nimCompileNative(int argCount, Value* args);
Value nimRunNative(int argCount, Value* args);
Value nimEvalCNative(int argCount, Value* args);

#endif // RUDY_SHELL_BRIDGE_H
