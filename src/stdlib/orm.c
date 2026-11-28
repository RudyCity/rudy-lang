#include "rudy/stdlib/orm.h"
#include "rudy/stdlib/builtin_internal.h"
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

    dictSetByCString(qb, "_type", OBJ_VAL(copyString("OrmQueryBuilder", 15)));
    {
        ObjList* paramList = newList();
        push(OBJ_VAL(paramList));
        dictSetByCString(qb, "where_params", OBJ_VAL(paramList));
        pop();
    }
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

    dictSetByCString(model, "_type", OBJ_VAL(copyString("OrmModel", 8)));
    dictSetByCString(model, "table", OBJ_VAL(copyString(tableName, (int)strlen(tableName))));
    dictSet(model, OBJ_VAL(copyString("fields", 6)), fieldsDict);
    pop(); /* KI-27 (T31): fieldsDict */
    dictSetByCString(model, "schema_sql", OBJ_VAL(newNative(modelSchemaSqlNative, "schema_sql", -1)));
    dictSetByCString(model, "query", OBJ_VAL(newNative(modelQueryNative, "query", -1)));

    lastCreatedModel = model;
    return pop();
}

/* ===========================================================================
 * Per-instance QueryBuilder / Model dispatch
 * ===========================================================================
 * The dicts created above also dispatch through the generic dict-method path
 * (selected by `_type`) so each builder owns its own state and the SQL can be
 * parameterized. The legacy `qb['where'](...)` subscript form keeps working
 * through the native entries stored in the dict.
 */

static void ormDeleteField(ObjDict* d, const char* key) {
    ObjString* k = copyString(key, (int)strlen(key));
    push(OBJ_VAL(k));
    dictDelete(d, OBJ_VAL(k));
    pop();
}

static void ormSetStringField(ObjDict* d, const char* key, const char* s) {
    ObjString* str = copyString(s, (int)strlen(s));
    push(OBJ_VAL(str));
    dictSetByCString(d, key, OBJ_VAL(str));
    pop();
}

static const char* ormGetStringField(ObjDict* d, const char* key) {
    Value v;
    if (dictGetByCString(d, key, &v) && IS_STRING(v)) return objStringChars(AS_STRING(v));
    return NULL;
}

static ObjList* ormGetParams(ObjDict* d) {
    Value v;
    if (dictGetByCString(d, "where_params", &v) && IS_LIST(v)) return AS_LIST(v);
    return NULL;
}

static void ormAppendCondition(ObjDict* qb, const char* cond) {
    const char* prev = ormGetStringField(qb, "where_sql");
    size_t need = strlen(cond) + (prev ? strlen(prev) : 0) + 8;
    char* combined = (char*)malloc(need);
    if (!combined) return;
    snprintf(combined, need, "%s%s%s", prev ? prev : "", prev ? " AND " : "", cond);
    ormSetStringField(qb, "where_sql", combined);
    free(combined);
}

static void ormBuildBuilderSql(ObjDict* qb, char* buf, size_t cap) {
    const char* table = ormGetStringField(qb, "table");
    const char* cols = ormGetStringField(qb, "columns_sql");
    const char* whereSql = ormGetStringField(qb, "where_sql");
    const char* order = ormGetStringField(qb, "order_clause");
    Value limitVal, offsetVal;

    int pos = snprintf(buf, cap, "SELECT %s FROM %s", cols ? cols : "*", table ? table : "items");
    if (whereSql && pos < (int)cap) {
        pos += snprintf(buf + pos, cap - (size_t)pos, " WHERE %s", whereSql);
    }
    if (order && pos < (int)cap) {
        pos += snprintf(buf + pos, cap - (size_t)pos, " ORDER BY %s", order);
    }
    if (dictGetByCString(qb, "limit_val", &limitVal) && IS_INT(limitVal) && pos < (int)cap) {
        pos += snprintf(buf + pos, cap - (size_t)pos, " LIMIT %lld", (long long)AS_INT(limitVal));
    }
    if (dictGetByCString(qb, "offset_val", &offsetVal) && IS_INT(offsetVal) && pos < (int)cap) {
        pos += snprintf(buf + pos, cap - (size_t)pos, " OFFSET %lld", (long long)AS_INT(offsetVal));
    }
}

bool ormQueryBuilderDispatchMethod(Value receiver, const char* methodName,
                                   int argCount, Value* args, Value* outResult) {
    ObjDict* qb = AS_DICT(receiver);

    if (strcmp(methodName, "select") == 0) {
        if (argCount < 1 || !IS_LIST(args[0])) {
            runtimeError("select() requires a list of column names.");
            return false;
        }
        ObjList* cols = AS_LIST(args[0]);
        char buf[1024];
        int pos = 0;
        buf[0] = '\0';
        for (int i = 0; i < cols->items.count; i++) {
            Value c = cols->items.values[i];
            if (!IS_STRING(c)) {
                runtimeError("select() column names must be strings.");
                return false;
            }
            pos += snprintf(buf + pos, sizeof(buf) - (size_t)pos, "%s%s",
                            pos > 0 ? ", " : "", objStringChars(AS_STRING(c)));
            if (pos >= (int)sizeof(buf)) break;
        }
        ormSetStringField(qb, "columns_sql", buf);
        *outResult = receiver;
        return true;
    }

    if (strcmp(methodName, "where") == 0) {
        char cond[1024];
        Value param = NONE_VAL;
        bool hasParam = false;
        if (argCount == 1 && IS_STRING(args[0])) {
            snprintf(cond, sizeof(cond), "%s", objStringChars(AS_STRING(args[0])));
        } else if (argCount == 2 && IS_STRING(args[0])) {
            snprintf(cond, sizeof(cond), "%s = ?", objStringChars(AS_STRING(args[0])));
            param = args[1];
            hasParam = true;
        } else if (argCount == 3 && IS_STRING(args[0]) && IS_STRING(args[1])) {
            /* The operator lands in the SQL text, so keep it to a known set. */
            static const char* allowedOps[] = {
                "=", "==", "!=", "<>", "<", "<=", ">", ">=", "LIKE", "NOT LIKE", "IS", "IS NOT", NULL
            };
            const char* op = objStringChars(AS_STRING(args[1]));
            bool allowed = false;
            for (int i = 0; allowedOps[i] != NULL; i++) {
                if (strcmp(op, allowedOps[i]) == 0) { allowed = true; break; }
            }
            if (!allowed) {
                runtimeError("where(): unsupported operator '%s'.", op);
                return false;
            }
            snprintf(cond, sizeof(cond), "%s %s ?",
                     objStringChars(AS_STRING(args[0])), op);
            param = args[2];
            hasParam = true;
        } else {
            runtimeError("where() expects (condition), (column, value) or (column, operator, value).");
            return false;
        }
        ormAppendCondition(qb, cond);
        if (hasParam) {
            ObjList* params = ormGetParams(qb);
            if (params) listAppend(params, param);
        }
        *outResult = receiver;
        return true;
    }

    if (strcmp(methodName, "order_by") == 0) {
        const char* col = (argCount >= 1 && IS_STRING(args[0])) ? objStringChars(AS_STRING(args[0])) : NULL;
        if (!col) {
            runtimeError("order_by() requires a column name.");
            return false;
        }
        const char* dir = "ASC";
        if (argCount >= 2) {
            if (IS_STRING(args[1])) {
                dir = objStringChars(AS_STRING(args[1]));
            } else if (IS_BOOL(args[1])) {
                dir = AS_BOOL(args[1]) ? "DESC" : "ASC";
            }
        }
        char order[320];
        snprintf(order, sizeof(order), "%s %s", col, dir);
        ormSetStringField(qb, "order_clause", order);
        *outResult = receiver;
        return true;
    }

    if (strcmp(methodName, "limit") == 0 || strcmp(methodName, "offset") == 0) {
        if (argCount < 1 || !IS_INT(args[0])) {
            runtimeError("%s() requires an integer.", methodName);
            return false;
        }
        dictSetByCString(qb, methodName[0] == 'l' ? "limit_val" : "offset_val", args[0]);
        *outResult = receiver;
        return true;
    }

    if (strcmp(methodName, "to_sql") == 0) {
        char sql[4096];
        ormBuildBuilderSql(qb, sql, sizeof(sql));
        *outResult = OBJ_VAL(copyString(sql, (int)strlen(sql)));
        return true;
    }

    if (strcmp(methodName, "params") == 0) {
        ObjList* params = ormGetParams(qb);
        ObjList* copy = newList();
        push(OBJ_VAL(copy));
        if (params) {
            for (int i = 0; i < params->items.count; i++) listAppend(copy, params->items.values[i]);
        }
        *outResult = pop();
        return true;
    }

    if (strcmp(methodName, "execute") == 0 || strcmp(methodName, "all") == 0 ||
        strcmp(methodName, "first") == 0) {
        if (argCount < 1 || !IS_SQLITE_DB(args[0])) {
            runtimeError("%s() requires a sqlite3 database handle as its argument.", methodName);
            return false;
        }
        char sql[4096];
        ormBuildBuilderSql(qb, sql, sizeof(sql));
        ObjList* params = ormGetParams(qb);
        int n = params ? params->items.count : 0;
        Value rows = sqliteDbQuery(AS_SQLITE_DB(args[0]), sql, n, params ? params->items.values : NULL);
        if (strcmp(methodName, "first") == 0) {
            if (IS_LIST(rows) && AS_LIST(rows)->items.count > 0) {
                *outResult = AS_LIST(rows)->items.values[0];
            } else {
                *outResult = NONE_VAL;
            }
            return true;
        }
        *outResult = rows;
        return true;
    }

    if (strcmp(methodName, "where_sql") == 0 || strcmp(methodName, "reset") == 0) {
        ormDeleteField(qb, "where_sql");
        ormDeleteField(qb, "columns_sql");
        ormDeleteField(qb, "order_clause");
        ormDeleteField(qb, "limit_val");
        ormDeleteField(qb, "offset_val");
        ObjList* params = ormGetParams(qb);
        if (params) params->items.count = 0;
        *outResult = receiver;
        return true;
    }

    return false;
}

/* Primary-key column of a model (first field declared with primary_key=True;
 * falls back to "id"). */
static const char* ormModelPrimaryKey(ObjDict* model, char* buf, size_t cap) {
    snprintf(buf, cap, "id");
    Value fieldsVal;
    if (!dictGetByCString(model, "fields", &fieldsVal) || !IS_DICT(fieldsVal)) return buf;
    ObjDict* fields = AS_DICT(fieldsVal);
    for (int i = 0; i < fields->capacity; i++) {
        if (!fields->entries[i].isOccupied || fields->entries[i].isTombstone) continue;
        Value key = fields->entries[i].key;
        Value def = fields->entries[i].value;
        if (!IS_STRING(key) || !IS_DICT(def)) continue;
        Value pkVal;
        if (dictGetByCString(AS_DICT(def), "primary_key", &pkVal) && IS_BOOL(pkVal) && AS_BOOL(pkVal)) {
            snprintf(buf, cap, "%s", objStringChars(AS_STRING(key)));
            return buf;
        }
    }
    return buf;
}

bool ormModelDispatchMethod(Value receiver, const char* methodName,
                            int argCount, Value* args, Value* outResult) {
    ObjDict* model = AS_DICT(receiver);
    const char* table = ormGetStringField(model, "table");
    if (!table) table = "items";

    if (strcmp(methodName, "schema_sql") == 0) {
        Value recv = receiver;
        *outResult = modelSchemaSqlNative(1, &recv);
        return true;
    }
    if (strcmp(methodName, "query") == 0) {
        Value qbArg = OBJ_VAL(copyString(table, (int)strlen(table)));
        push(qbArg);
        Value qb = ormCreateQueryBuilder(1, &qbArg);
        pop();
        *outResult = qb;
        return true;
    }

    bool needsDb = (strcmp(methodName, "create_table") == 0 || strcmp(methodName, "save") == 0 ||
                    strcmp(methodName, "find") == 0 || strcmp(methodName, "all") == 0 ||
                    strcmp(methodName, "update") == 0 || strcmp(methodName, "delete") == 0 ||
                    strcmp(methodName, "count") == 0);
    if (!needsDb) return false;

    if (argCount < 1 || !IS_SQLITE_DB(args[0])) {
        runtimeError("orm.Model.%s() requires a sqlite3 database handle as its first argument.", methodName);
        return false;
    }
    ObjSqliteDb* db = AS_SQLITE_DB(args[0]);
    char pk[128];
    ormModelPrimaryKey(model, pk, sizeof(pk));

    if (strcmp(methodName, "create_table") == 0) {
        Value recv = receiver;
        Value schema = modelSchemaSqlNative(1, &recv);
        if (!IS_STRING(schema)) { *outResult = INT_VAL(0); return true; }
        int affected = 0;
        if (!sqliteDbExecute(db, objStringChars(AS_STRING(schema)), 0, NULL, &affected)) return false;
        *outResult = INT_VAL(affected);
        return true;
    }

    if (strcmp(methodName, "save") == 0) {
        if (argCount < 2 || !IS_DICT(args[1])) {
            runtimeError("save() requires (db, {column: value}).");
            return false;
        }
        ObjDict* values = AS_DICT(args[1]);
        char cols[1024], marks[512], sql[2048];
        int cpos = 0, mpos = 0;
        cols[0] = '\0'; marks[0] = '\0';
        int n = 0;
        for (int i = 0; i < values->capacity; i++) {
            if (!values->entries[i].isOccupied || values->entries[i].isTombstone) continue;
            Value key = values->entries[i].key;
            if (!IS_STRING(key)) continue;
            push(values->entries[i].value); /* root + contiguous param storage */
            n++;
            cpos += snprintf(cols + cpos, sizeof(cols) - (size_t)cpos, "%s%s",
                             n > 1 ? ", " : "", objStringChars(AS_STRING(key)));
            mpos += snprintf(marks + mpos, sizeof(marks) - (size_t)mpos, "%s?",
                             n > 1 ? ", " : "");
        }
        snprintf(sql, sizeof(sql), "INSERT INTO %s (%s) VALUES (%s)", table, cols, marks);
        Value* params = vm.stackTop - n;
        int affected = 0;
        bool ok = sqliteDbExecute(db, sql, n, params, &affected);
        vm.stackTop -= n;
        if (!ok) return false;
        Value idRows = sqliteDbQuery(db, "SELECT last_insert_rowid() AS id", 0, NULL);
        if (IS_LIST(idRows) && AS_LIST(idRows)->items.count > 0) {
            Value row = AS_LIST(idRows)->items.values[0];
            Value idVal;
            if (IS_DICT(row) && dictGetByCString(AS_DICT(row), "id", &idVal)) {
                *outResult = idVal;
                return true;
            }
        }
        *outResult = INT_VAL(affected);
        return true;
    }

    if (strcmp(methodName, "find") == 0) {
        if (argCount < 2) { runtimeError("find() requires (db, primary_key)."); return false; }
        char sql[512];
        snprintf(sql, sizeof(sql), "SELECT * FROM %s WHERE %s = ? LIMIT 1", table, pk);
        Value params[1] = { args[1] };
        Value rows = sqliteDbQuery(db, sql, 1, params);
        if (IS_LIST(rows) && AS_LIST(rows)->items.count > 0) {
            *outResult = AS_LIST(rows)->items.values[0];
        } else {
            *outResult = NONE_VAL;
        }
        return true;
    }

    if (strcmp(methodName, "all") == 0) {
        char sql[512];
        snprintf(sql, sizeof(sql), "SELECT * FROM %s", table);
        *outResult = sqliteDbQuery(db, sql, 0, NULL);
        return true;
    }

    if (strcmp(methodName, "count") == 0) {
        char sql[512];
        snprintf(sql, sizeof(sql), "SELECT COUNT(*) AS n FROM %s", table);
        Value rows = sqliteDbQuery(db, sql, 0, NULL);
        if (IS_LIST(rows) && AS_LIST(rows)->items.count > 0) {
            Value row = AS_LIST(rows)->items.values[0];
            Value nVal;
            if (IS_DICT(row) && dictGetByCString(AS_DICT(row), "n", &nVal)) {
                *outResult = nVal;
                return true;
            }
        }
        *outResult = INT_VAL(0);
        return true;
    }

    if (strcmp(methodName, "update") == 0) {
        if (argCount < 3 || !IS_DICT(args[2])) {
            runtimeError("update() requires (db, primary_key, {column: value}).");
            return false;
        }
        ObjDict* values = AS_DICT(args[2]);
        char sets[1024], sql[2048];
        int spos = 0;
        int n = 0;
        sets[0] = '\0';
        for (int i = 0; i < values->capacity; i++) {
            if (!values->entries[i].isOccupied || values->entries[i].isTombstone) continue;
            Value key = values->entries[i].key;
            if (!IS_STRING(key)) continue;
            push(values->entries[i].value);
            n++;
            spos += snprintf(sets + spos, sizeof(sets) - (size_t)spos, "%s%s = ?",
                              n > 1 ? ", " : "", objStringChars(AS_STRING(key)));
        }
        push(args[1]); /* primary key value, last parameter */
        snprintf(sql, sizeof(sql), "UPDATE %s SET %s WHERE %s = ?", table, sets, pk);
        Value* params = vm.stackTop - (n + 1);
        int affected = 0;
        bool ok = sqliteDbExecute(db, sql, n + 1, params, &affected);
        vm.stackTop -= (n + 1);
        if (!ok) return false;
        *outResult = INT_VAL(affected);
        return true;
    }

    if (strcmp(methodName, "delete") == 0) {
        if (argCount < 2) { runtimeError("delete() requires (db, primary_key)."); return false; }
        char sql[512];
        snprintf(sql, sizeof(sql), "DELETE FROM %s WHERE %s = ?", table, pk);
        Value params[1] = { args[1] };
        int affected = 0;
        if (!sqliteDbExecute(db, sql, 1, params, &affected)) return false;
        *outResult = INT_VAL(affected);
        return true;
    }

    return false;
}
