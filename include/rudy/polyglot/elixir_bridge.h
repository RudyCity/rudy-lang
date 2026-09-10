#ifndef RUDY_ELIXIR_BRIDGE_H
#define RUDY_ELIXIR_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Elixir / Erlang BEAM Concurrency & Pattern Matching Engine for RudyLang
Value elixirIsAvailableNative(int argCount, Value* args);
Value elixirVersionNative(int argCount, Value* args);
Value elixirEvalNative(int argCount, Value* args);
Value elixirSpawnNative(int argCount, Value* args);
Value elixirSendNative(int argCount, Value* args);
Value elixirPatternMatchNative(int argCount, Value* args);

#endif // RUDY_ELIXIR_BRIDGE_H
