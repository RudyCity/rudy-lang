#ifndef RUDY_GO_BRIDGE_H
#define RUDY_GO_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Go / Golang Bridge & Channel Concurrency for RudyLang
Value goIsAvailableNative(int argCount, Value* args);
Value goVersionNative(int argCount, Value* args);
Value goLoadPluginNative(int argCount, Value* args);
Value goCallNative(int argCount, Value* args);
Value goChannelNative(int argCount, Value* args);

#endif // RUDY_GO_BRIDGE_H
