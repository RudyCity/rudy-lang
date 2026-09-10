#ifndef RUDY_RUBY_BRIDGE_H
#define RUDY_RUBY_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Ruby / mruby Engine & Bridge for RudyLang
Value rubyIsAvailableNative(int argCount, Value* args);
Value rubyVersionNative(int argCount, Value* args);
Value rubyEvalNative(int argCount, Value* args);
Value rubyExecNative(int argCount, Value* args);
Value rubyCallNative(int argCount, Value* args);
Value rubySetGlobalNative(int argCount, Value* args);
Value rubyGetGlobalNative(int argCount, Value* args);

#endif // RUDY_RUBY_BRIDGE_H
