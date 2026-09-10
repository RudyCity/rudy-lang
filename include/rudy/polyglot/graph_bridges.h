#ifndef RUDY_GRAPH_BRIDGES_H
#define RUDY_GRAPH_BRIDGES_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Cypher Graph Query & GraphQL Engine for RudyLang
Value cypherIsAvailableNative(int argCount, Value* args);
Value cypherVersionNative(int argCount, Value* args);
Value cypherQueryNative(int argCount, Value* args);
Value cypherMatchNative(int argCount, Value* args);

Value graphqlIsAvailableNative(int argCount, Value* args);
Value graphqlVersionNative(int argCount, Value* args);
Value graphqlSchemaNative(int argCount, Value* args);
Value graphqlQueryNative(int argCount, Value* args);
Value graphqlMutateNative(int argCount, Value* args);

#endif // RUDY_GRAPH_BRIDGES_H
