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

#ifdef __cplusplus
}
#endif

#endif // RUDY_ORM_H
