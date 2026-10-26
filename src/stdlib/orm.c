#include "rudy/stdlib/orm.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static ObjDict* lastCreatedQb = NULL;
static ObjDict* lastCreatedModel = NULL;

// ---------------------------------------------------------------------------
// QueryBuilder native callbacks
// ---------------------------------------------------------------------------

static Value qbWhereNative(int argCount, Value* args) {
    ObjDict* self = lastCreatedQb;
    const char* cond = NULL;
    if (argCount >= 2 && IS_DICT(args[0]) && IS_STRING(args[1])) {
        self = AS_DICT(args[0]);
        cond = objStringChars(AS_STRING(args[1]));
    } else if (argCount >= 1 && IS_STRING(args[0])) {
        cond = objStringChars(AS_STRING(args[0]));
    }
    if (!self || !cond) {
        runtimeError("where() requires a SQL condition string.");
        return NONE_VAL;
    }
    dictSetByCString(self, "where_clause", OBJ_VAL(copyString(cond, (int)strlen(cond))));
    return OBJ_VAL(self);
}

static Value qbLimitNative(int argCount, Value* args) {
    ObjDict* self = lastCreatedQb;
    int64_t limitVal = 0;
    bool hasLimit = false;

    if (argCount >= 2 && IS_DICT(args[0]) && IS_INT(args[1])) {
        self = AS_DICT(args[0]);
        limitVal = AS_INT(args[1]);
        hasLimit = true;
    } else if (argCount >= 1 && IS_INT(args[0])) {
        limitVal = AS_INT(args[0]);
        hasLimit = true;
    }

    if (!self || !hasLimit) {
        runtimeError("limit() requires an integer limit.");
        return NONE_VAL;
    }
    dictSet(self, OBJ_VAL(copyString("limit_val", 9)), INT_VAL(limitVal));
    return OBJ_VAL(self);
}

static Value qbOffsetNative(int argCount, Value* args) {
    ObjDict* self = lastCreatedQb;
    int64_t offsetVal = 0;
    bool hasOffset = false;

    if (argCount >= 2 && IS_DICT(args[0]) && IS_INT(args[1])) {
        self = AS_DICT(args[0]);
        offsetVal = AS_INT(args[1]);
        hasOffset = true;
    } else if (argCount >= 1 && IS_INT(args[0])) {
        offsetVal = AS_INT(args[0]);
        hasOffset = true;
    }

    if (!self || !hasOffset) {
        runtimeError("offset() requires an integer offset.");
        return NONE_VAL;
    }
    dictSet(self, OBJ_VAL(copyString("offset_val", 10)), INT_VAL(offsetVal));
    return OBJ_VAL(self);
}

static Value qbOrderByNative(int argCount, Value* args) {
    ObjDict* self = lastCreatedQb;
    const char* col = NULL;
    const char* dir = "ASC";

    if (argCount >= 2 && IS_DICT(args[0]) && IS_STRING(args[1])) {
        self = AS_DICT(args[0]);
        col = objStringChars(AS_STRING(args[1]));
        if (argCount >= 3 && IS_STRING(args[2])) dir = objStringChars(AS_STRING(args[2]));
    } else if (argCount >= 1 && IS_STRING(args[0])) {
        col = objStringChars(AS_STRING(args[0]));
        if (argCount >= 2 && IS_STRING(args[1])) dir = objStringChars(AS_STRING(args[1]));
    }

    if (!self || !col) {
        runtimeError("order_by() requires a column name string.");
        return NONE_VAL;
    }
    char orderBuf[256];
    snprintf(orderBuf, sizeof(orderBuf), "%s %s", col, dir);
    dictSetByCString(self, "order_clause", OBJ_VAL(copyString(orderBuf, (int)strlen(orderBuf))));
    return OBJ_VAL(self);
}

static Value qbToSqlNative(int argCount, Value* args) {
    ObjDict* self = (argCount >= 1 && IS_DICT(args[0])) ? AS_DICT(args[0]) : lastCreatedQb;
    if (!self) {
        runtimeError("to_sql() requires a QueryBuilder object.");
        return NONE_VAL;
    }

    Value tableVal;
    const char* table = "table";
    if (dictGet(self, OBJ_VAL(copyString("table", 5)), &tableVal) && IS_STRING(tableVal)) {
        table = objStringChars(AS_STRING(tableVal));
    }

    char sql[2048];
    int pos = snprintf(sql, sizeof(sql), "SELECT * FROM %s", table);

    Value whereVal;
    if (dictGet(self, OBJ_VAL(copyString("where_clause", 12)), &whereVal) && IS_STRING(whereVal)) {
        pos += snprintf(sql + pos, sizeof(sql) - pos, " WHERE %s", objStringChars(AS_STRING(whereVal)));
    }

    Value orderVal;
    if (dictGet(self, OBJ_VAL(copyString("order_clause", 12)), &orderVal) && IS_STRING(orderVal)) {
        pos += snprintf(sql + pos, sizeof(sql) - pos, " ORDER BY %s", objStringChars(AS_STRING(orderVal)));
    }

    Value limitVal;
    if (dictGet(self, OBJ_VAL(copyString("limit_val", 9)), &limitVal) && IS_INT(limitVal)) {
        pos += snprintf(sql + pos, sizeof(sql) - pos, " LIMIT %lld", (long long)AS_INT(limitVal));
    }

    Value offsetVal;
    if (dictGet(self, OBJ_VAL(copyString("offset_val", 10)), &offsetVal) && IS_INT(offsetVal)) {
        pos += snprintf(sql + pos, sizeof(sql) - pos, " OFFSET %lld", (long long)AS_INT(offsetVal));
    }

    return OBJ_VAL(copyString(sql, (int)strlen(sql)));
}

Value ormCreateQueryBuilder(int argCount, Value* args) {
    const char* tableName = (argCount >= 1 && IS_STRING(args[0])) ? objStringChars(AS_STRING(args[0])) : "items";

    ObjDict* qb = newDict();
    push(OBJ_VAL(qb));

    dictSetByCString(qb, "table", OBJ_VAL(copyString(tableName, (int)strlen(tableName))));
    dictSetByCString(qb, "where", OBJ_VAL(newNative(qbWhereNative, "where", -1)));
    dictSetByCString(qb, "limit", OBJ_VAL(newNative(qbLimitNative, "limit", -1)));
    dictSetByCString(qb, "offset", OBJ_VAL(newNative(qbOffsetNative, "offset", -1)));
    dictSetByCString(qb, "order_by", OBJ_VAL(newNative(qbOrderByNative, "order_by", -1)));
    dictSetByCString(qb, "to_sql", OBJ_VAL(newNative(qbToSqlNative, "to_sql", -1)));

    lastCreatedQb = qb;
    return pop();
}

Value ormCreateField(int argCount, Value* args) {
    const char* fieldType = (argCount >= 1 && IS_STRING(args[0])) ? objStringChars(AS_STRING(args[0])) : "TEXT";
    bool isPk = (argCount >= 2 && IS_BOOL(args[1])) ? AS_BOOL(args[1]) : false;
    bool isNullable = (argCount >= 3 && IS_BOOL(args[2])) ? AS_BOOL(args[2]) : true;

    ObjDict* field = newDict();
    push(OBJ_VAL(field));
    dictSetByCString(field, "type", OBJ_VAL(copyString(fieldType, (int)strlen(fieldType))));
    dictSet(field, OBJ_VAL(copyString("primary_key", 11)), BOOL_VAL(isPk));
    dictSet(field, OBJ_VAL(copyString("nullable", 8)), BOOL_VAL(isNullable));
    return pop();
}

static Value modelSchemaSqlNative(int argCount, Value* args) {
    ObjDict* self = (argCount >= 1 && IS_DICT(args[0])) ? AS_DICT(args[0]) : lastCreatedModel;
    if (!self) {
        runtimeError("schema_sql() requires a Model object.");
        return NONE_VAL;
    }

    Value tableVal;
    const char* table = "table";
    if (dictGet(self, OBJ_VAL(copyString("table", 5)), &tableVal) && IS_STRING(tableVal)) {
        table = objStringChars(AS_STRING(tableVal));
    }

    char sql[4096];
    int pos = snprintf(sql, sizeof(sql), "CREATE TABLE IF NOT EXISTS %s (", table);

    Value fieldsVal;
    if (dictGet(self, OBJ_VAL(copyString("fields", 6)), &fieldsVal) && IS_DICT(fieldsVal)) {
        ObjDict* fields = AS_DICT(fieldsVal);
        bool first = true;
        for (int i = 0; i < fields->capacity; i++) {
            if (fields->entries[i].isOccupied && !fields->entries[i].isTombstone) {
                Value k = fields->entries[i].key;
                Value v = fields->entries[i].value;
                if (!first) pos += snprintf(sql + pos, sizeof(sql) - pos, ", ");
                first = false;

                const char* fname = IS_STRING(k) ? objStringChars(AS_STRING(k)) : "col";
                const char* ftype = "TEXT";
                bool isPk = false;

                if (IS_DICT(v)) {
                    ObjDict* fd = AS_DICT(v);
                    Value tVal, pkVal;
                    if (dictGet(fd, OBJ_VAL(copyString("type", 4)), &tVal) && IS_STRING(tVal)) {
                        ftype = objStringChars(AS_STRING(tVal));
                    }
                    if (dictGet(fd, OBJ_VAL(copyString("primary_key", 11)), &pkVal) && IS_BOOL(pkVal)) {
                        isPk = AS_BOOL(pkVal);
                    }
                } else if (IS_STRING(v)) {
                    ftype = objStringChars(AS_STRING(v));
                }

                if (isPk) {
                    pos += snprintf(sql + pos, sizeof(sql) - pos, "%s %s PRIMARY KEY", fname, ftype);
                } else {
                    pos += snprintf(sql + pos, sizeof(sql) - pos, "%s %s", fname, ftype);
                }
            }
        }
    }
    pos += snprintf(sql + pos, sizeof(sql) - pos, ");");
    return OBJ_VAL(copyString(sql, (int)strlen(sql)));
}

static Value modelQueryNative(int argCount, Value* args) {
    ObjDict* self = (argCount >= 1 && IS_DICT(args[0])) ? AS_DICT(args[0]) : lastCreatedModel;
    if (!self) {
        runtimeError("query() requires a Model object.");
        return NONE_VAL;
    }
    Value tableVal;
    if (dictGet(self, OBJ_VAL(copyString("table", 5)), &tableVal) && IS_STRING(tableVal)) {
        Value qbArgs[1] = { tableVal };
        return ormCreateQueryBuilder(1, qbArgs);
    }
    return ormCreateQueryBuilder(0, NULL);
}

Value ormCreateModel(int argCount, Value* args) {
    const char* tableName = (argCount >= 1 && IS_STRING(args[0])) ? objStringChars(AS_STRING(args[0])) : "items";
    Value fieldsDict = (argCount >= 2 && IS_DICT(args[1])) ? args[1] : OBJ_VAL(newDict());

    ObjDict* model = newDict();
    push(OBJ_VAL(model));
    push(fieldsDict); /* KI-27 (T31): the default dict is a fresh C
                       * local across model's allocations */

    dictSetByCString(model, "table", OBJ_VAL(copyString(tableName, (int)strlen(tableName))));
    dictSet(model, OBJ_VAL(copyString("fields", 6)), fieldsDict);
    pop(); /* KI-27 (T31): fieldsDict */
    dictSetByCString(model, "schema_sql", OBJ_VAL(newNative(modelSchemaSqlNative, "schema_sql", -1)));
    dictSetByCString(model, "query", OBJ_VAL(newNative(modelQueryNative, "query", -1)));

    lastCreatedModel = model;
    return pop();
}
