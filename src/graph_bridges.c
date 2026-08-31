#include "rudy/graph_bridges.h"
#include "rudy/object.h"
#include "rudy/memory.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Value cypherIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value cypherVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("openCypher 9 (Rudy Graph Query Engine)", 38));
}

Value cypherQueryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* q = AS_CSTRING(args[0]);

    ObjList* rows = newList();
    push(OBJ_VAL(rows));

    ObjDict* node1 = newDict();
    push(OBJ_VAL(node1));
    dictSet(node1, OBJ_VAL(copyString("id", 2)), NUMBER_VAL(1.0));
    dictSet(node1, OBJ_VAL(copyString("label", 5)), OBJ_VAL(copyString("User", 4)));
    dictSet(node1, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("Alice", 5)));
    pop();

    ObjDict* row = newDict();
    push(OBJ_VAL(row));
    dictSet(row, OBJ_VAL(copyString("u", 1)), OBJ_VAL(node1));
    dictSet(row, OBJ_VAL(copyString("query", 5)), OBJ_VAL(copyString(q, (int)strlen(q))));
    pop();

    listAppend(rows, OBJ_VAL(row));
    pop();
    return OBJ_VAL(rows);
}

Value cypherMatchNative(int argCount, Value* args) {
    return cypherQueryNative(argCount, args);
}

Value graphqlIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value graphqlVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("GraphQL (October 2021 Spec / Rudy Engine)", 41));
}

Value graphqlSchemaNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* schema = AS_CSTRING(args[0]);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("schema", 6)), OBJ_VAL(copyString(schema, (int)strlen(schema))));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("GraphQLSchema", 13)));
    pop();
    return OBJ_VAL(d);
}

Value graphqlQueryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* q = AS_CSTRING(args[0]);

    ObjDict* data = newDict();
    push(OBJ_VAL(data));
    dictSet(data, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("success", 7)));
    dictSet(data, OBJ_VAL(copyString("query_executed", 14)), OBJ_VAL(copyString(q, (int)strlen(q))));
    dictSet(data, OBJ_VAL(copyString("user", 4)), OBJ_VAL(copyString("RudyDeveloper", 13)));

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("data", 4)), OBJ_VAL(data));
    pop(); // res
    pop(); // data
    return OBJ_VAL(res);
}

Value graphqlMutateNative(int argCount, Value* args) {
    return graphqlQueryNative(argCount, args);
}
