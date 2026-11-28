#ifndef RUDY_ORM_H
#define RUDY_ORM_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// Create an Active-Record style Model definition
Value ormCreateModel(int argCount, Value* args);

// Create a chainable SQL Query Builder for a table
Value ormCreateQueryBuilder(int argCount, Value* args);

// Field definition helper (e.g. Field("integer", primary_key=True))
Value ormCreateField(int argCount, Value* args);

// Per-instance method dispatch for the dicts above (selected by their _type in
// the generic dict-method dispatcher).
bool ormQueryBuilderDispatchMethod(Value receiver, const char* methodName,
                                   int argCount, Value* args, Value* outResult);
bool ormModelDispatchMethod(Value receiver, const char* methodName,
                            int argCount, Value* args, Value* outResult);

#ifdef __cplusplus
}
#endif

#endif // RUDY_ORM_H
