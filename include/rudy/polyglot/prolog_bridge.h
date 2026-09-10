#ifndef RUDY_PROLOG_BRIDGE_H
#define RUDY_PROLOG_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Prolog / Datalog Symbolic Reasoning & Logic Inference Engine for RudyLang
Value prologIsAvailableNative(int argCount, Value* args);
Value prologVersionNative(int argCount, Value* args);
Value prologAssertzNative(int argCount, Value* args);
Value prologRuleNative(int argCount, Value* args);
Value prologQueryNative(int argCount, Value* args);
Value prologRetractNative(int argCount, Value* args);
Value prologClearNative(int argCount, Value* args);

#endif // RUDY_PROLOG_BRIDGE_H
