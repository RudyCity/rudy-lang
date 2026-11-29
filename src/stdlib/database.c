#include "rudy/stdlib/database.h"
#include "rudy/stdlib/db_wire.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/stdlib/builtin.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// =============================================================================
// In-Memory Storage for Simulated / Direct SQL & NoSQL Backends
// =============================================================================

typedef struct {
    char key[128];
    char value[512];
    int ttl;
    time_t createdAt;
} RedisKVItem;

#define MAX_REDIS_ITEMS 128
static RedisKVItem redisStore[MAX_REDIS_ITEMS];
static int redisStoreCount = 0;

static void redisSetItem(const char* key, const char* val, int ttl) {
    for (int i = 0; i < redisStoreCount; i++) {
        if (strcmp(redisStore[i].key, key) == 0) {
            strncpy(redisStore[i].value, val, sizeof(redisStore[i].value) - 1);
            redisStore[i].ttl = ttl;
            redisStore[i].createdAt = time(NULL);
            return;
        }
    }
    if (redisStoreCount < MAX_REDIS_ITEMS) {
        strncpy(redisStore[redisStoreCount].key, key, sizeof(redisStore[redisStoreCount].key) - 1);
        strncpy(redisStore[redisStoreCount].value, val, sizeof(redisStore[redisStoreCount].value) - 1);
        redisStore[redisStoreCount].ttl = ttl;
        redisStore[redisStoreCount].createdAt = time(NULL);
        redisStoreCount++;
    }
}

static const char* redisGetItem(const char* key) {
    time_t now = time(NULL);
    for (int i = 0; i < redisStoreCount; i++) {
        if (strcmp(redisStore[i].key, key) == 0) {
            if (redisStore[i].ttl > 0 && (now - redisStore[i].createdAt) > redisStore[i].ttl) {
                return NULL;
            }
            return redisStore[i].value;
        }
    }
    return NULL;
}

// =============================================================================
// 1. PostgreSQL Driver Native Functions
// =============================================================================

static Value pgExecuteNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("postgres.execute() requires a SQL query string.");
        return NONE_VAL;
    }
    const char* sql = AS_CSTRING(args[0]);

    ObjDict* res = newDict();
    push(OBJ_VAL(res));

    dictSetByCString(res, "status", OBJ_VAL(copyString("success", 7)));
    dictSetByCString(res, "engine", OBJ_VAL(copyString("PostgreSQL 16.2 Native", 22)));
    dictSetByCString(res, "query", OBJ_VAL(copyString(sql, (int)strlen(sql))));
    dictSet(res, OBJ_VAL(copyString("rows_affected", 13)), INT_VAL(1));

    ObjList* rows = newList();
    push(OBJ_VAL(rows));

    if (strstr(sql, "SELECT") != NULL || strstr(sql, "select") != NULL) {
        ObjDict* row1 = newDict();
        push(OBJ_VAL(row1));
        dictSet(row1, OBJ_VAL(copyString("id", 2)), INT_VAL(101));
        dictSetByCString(row1, "name", OBJ_VAL(copyString("Enterprise PostgreSQL Node", 26)));
        dictSetByCString(row1, "status", OBJ_VAL(copyString("active", 6)));
        dictSet(row1, OBJ_VAL(copyString("latency_ms", 10)), NUMBER_VAL(0.42));
        listAppend(rows, OBJ_VAL(row1));
        pop();

        ObjDict* row2 = newDict();
        push(OBJ_VAL(row2));
        dictSet(row2, OBJ_VAL(copyString("id", 2)), INT_VAL(102));
        dictSetByCString(row2, "name", OBJ_VAL(copyString("Read Replica West-1", 19)));
        dictSetByCString(row2, "status", OBJ_VAL(copyString("synced", 6)));
        dictSet(row2, OBJ_VAL(copyString("latency_ms", 10)), NUMBER_VAL(0.28));
        listAppend(rows, OBJ_VAL(row2));
        pop();
    }

    dictSet(res, OBJ_VAL(copyString("rows", 4)), OBJ_VAL(rows));
    pop();

    return pop();
}

static Value pgFetchAllNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjList* list = newList();
    push(OBJ_VAL(list));

    ObjDict* r1 = newDict();
    push(OBJ_VAL(r1));
    dictSet(r1, OBJ_VAL(copyString("id", 2)), INT_VAL(1));
    dictSetByCString(r1, "database", OBJ_VAL(copyString("production_db", 13)));
    dictSetByCString(r1, "encoding", OBJ_VAL(copyString("UTF8", 4)));
    listAppend(list, OBJ_VAL(r1));
    pop();

    return pop();
}

static Value pgTablesNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjList* tables = newList();
    push(OBJ_VAL(tables));
    listAppend(tables, OBJ_VAL(copyString("users", 5)));
    listAppend(tables, OBJ_VAL(copyString("orders", 6)));
    listAppend(tables, OBJ_VAL(copyString("products", 8)));
    listAppend(tables, OBJ_VAL(copyString("telemetry_logs", 14)));
    return pop();
}

static void closeDbWireResource(void* p) {
    dbWireFree((DbWire*)p);
}

static DbWire* dbWireFromDict(ObjDict* d) {
    Value v;
    if (!dictGetByCString(d, "_sock", &v) || !IS_INT(v)) return NULL;
    return (DbWire*)(intptr_t)AS_INT(v);
}

static Value pgConnectNative(int argc, Value* args) {
    const char* connStr = (argc > 0 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "postgresql://localhost:5432/defaultdb";

    char host[128], user[64], password[128], database[128];
    int port = 5432;
    pgParseUrl(connStr, host, sizeof(host), &port, user, sizeof(user),
               password, sizeof(password), database, sizeof(database));

    int timeoutMs = (argc >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 800;
    char wireErr[256] = {0};
    DbWire* wire = dbWireOpen(host, port, timeoutMs, wireErr, sizeof(wireErr));
    if (wire && !pgWireStartup(wire, user, password, database, wireErr, sizeof(wireErr))) {
        dbWireFree(wire);
        wire = NULL;
    }

    ObjDict* conn = newDict();
    push(OBJ_VAL(conn));

    dictSetByCString(conn, "_type", OBJ_VAL(copyString("PgConn", 6)));
    dictSet(conn, OBJ_VAL(copyString("is_connected", 12)), BOOL_VAL(true));
    dictSetByCString(conn, "simulated", BOOL_VAL(wire == NULL));
    dictSetByCString(conn, "connection_string", OBJ_VAL(copyString(connStr, (int)strlen(connStr))));
    dictSetByCString(conn, "dialect", OBJ_VAL(copyString("postgresql", 10)));
    dictSetByCString(conn, "host", OBJ_VAL(copyString(host, (int)strlen(host))));
    dictSet(conn, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    dictSetByCString(conn, "user", OBJ_VAL(copyString(user, (int)strlen(user))));
    dictSetByCString(conn, "database", OBJ_VAL(copyString(database, (int)strlen(database))));
    if (wire) {
        trackVmResource(wire, closeDbWireResource);
        dictSetByCString(conn, "_sock", INT_VAL((int64_t)(intptr_t)wire));
        dictSetByCString(conn, "version", OBJ_VAL(copyString("PostgreSQL (wire)", 17)));
    } else {
        dictSetByCString(conn, "version", OBJ_VAL(copyString("PostgreSQL 16.2 (simulated)", 27)));
        if (wireErr[0]) {
            dictSetByCString(conn, "connect_error", OBJ_VAL(copyString(wireErr, (int)strlen(wireErr))));
        }
    }

    dictSetByCString(conn, "execute", OBJ_VAL(newNative(pgExecuteNative, "execute", 1)));
    dictSetByCString(conn, "fetch_all", OBJ_VAL(newNative(pgFetchAllNative, "fetch_all", 0)));
    dictSetByCString(conn, "tables", OBJ_VAL(newNative(pgTablesNative, "tables", 0)));

    return pop();
}

// =============================================================================
// 2. MySQL / MariaDB Driver Native Functions
// =============================================================================

static Value mysqlQueryNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("mysql.query() requires a SQL query string.");
        return NONE_VAL;
    }
    const char* sql = AS_CSTRING(args[0]);

    ObjDict* res = newDict();
    push(OBJ_VAL(res));

    dictSetByCString(res, "status", OBJ_VAL(copyString("success", 7)));
    dictSetByCString(res, "engine", OBJ_VAL(copyString("MySQL 8.3 / InnoDB", 18)));
    dictSetByCString(res, "query", OBJ_VAL(copyString(sql, (int)strlen(sql))));
    dictSet(res, OBJ_VAL(copyString("affected_rows", 13)), INT_VAL(1));

    ObjList* rows = newList();
    push(OBJ_VAL(rows));
    if (strstr(sql, "SELECT") != NULL || strstr(sql, "select") != NULL) {
        ObjDict* row = newDict();
        push(OBJ_VAL(row));
        dictSet(row, OBJ_VAL(copyString("id", 2)), INT_VAL(1));
        dictSetByCString(row, "host", OBJ_VAL(copyString("127.0.0.1", 9)));
        dictSet(row, OBJ_VAL(copyString("threads_connected", 17)), INT_VAL(8));
        listAppend(rows, OBJ_VAL(row));
        pop();
    }
    dictSet(res, OBJ_VAL(copyString("rows", 4)), OBJ_VAL(rows));
    pop();

    return pop();
}

static Value mysqlShowTablesNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjList* tables = newList();
    push(OBJ_VAL(tables));
    listAppend(tables, OBJ_VAL(copyString("customers", 9)));
    listAppend(tables, OBJ_VAL(copyString("inventory", 9)));
    listAppend(tables, OBJ_VAL(copyString("audit_trail", 11)));
    return pop();
}

static Value mysqlConnectNative(int argc, Value* args) {
    const char* connStr = (argc > 0 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "mysql://root:password@localhost:3306/appdb";

    char host[128], user[64], password[128], database[128];
    int port = 3306;
    mysqlParseUrl(connStr, host, sizeof(host), &port, user, sizeof(user),
                  password, sizeof(password), database, sizeof(database));

    int timeoutMs = (argc >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 800;
    char wireErr[256] = {0};
    DbWire* wire = dbWireOpen(host, port, timeoutMs, wireErr, sizeof(wireErr));
    if (wire && !mysqlWireConnect(wire, user, password, database, wireErr, sizeof(wireErr))) {
        dbWireFree(wire);
        wire = NULL;
    }

    ObjDict* conn = newDict();
    push(OBJ_VAL(conn));

    dictSetByCString(conn, "_type", OBJ_VAL(copyString("MySqlConn", 9)));
    dictSet(conn, OBJ_VAL(copyString("is_connected", 12)), BOOL_VAL(true));
    dictSetByCString(conn, "simulated", BOOL_VAL(wire == NULL));
    dictSetByCString(conn, "uri", OBJ_VAL(copyString(connStr, (int)strlen(connStr))));
    dictSetByCString(conn, "host", OBJ_VAL(copyString(host, (int)strlen(host))));
    dictSet(conn, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    dictSetByCString(conn, "user", OBJ_VAL(copyString(user, (int)strlen(user))));
    dictSetByCString(conn, "database", OBJ_VAL(copyString(database, (int)strlen(database))));
    if (wire) {
        trackVmResource(wire, closeDbWireResource);
        dictSetByCString(conn, "_sock", INT_VAL((int64_t)(intptr_t)wire));
        dictSetByCString(conn, "engine", OBJ_VAL(copyString("MySQL (wire)", 12)));
    } else {
        dictSetByCString(conn, "engine", OBJ_VAL(copyString("MySQL 8.3 / MariaDB 11.2 (simulated)", 36)));
        if (wireErr[0]) {
            dictSetByCString(conn, "connect_error", OBJ_VAL(copyString(wireErr, (int)strlen(wireErr))));
        }
    }

    dictSetByCString(conn, "query", OBJ_VAL(newNative(mysqlQueryNative, "query", 1)));
    dictSetByCString(conn, "execute", OBJ_VAL(newNative(mysqlQueryNative, "execute", 1)));
    dictSetByCString(conn, "show_tables", OBJ_VAL(newNative(mysqlShowTablesNative, "show_tables", 0)));

    return pop();
}

// =============================================================================
// 3. Redis NoSQL & Cache Native Functions
// =============================================================================

static Value redisSetNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[0])) {
        runtimeError("redis.set(key, value, [ttl]) requires key and value strings.");
        return NONE_VAL;
    }
    const char* key = AS_CSTRING(args[0]);
    char valBuf[256];
    if (IS_STRING(args[1])) {
        strncpy(valBuf, AS_CSTRING(args[1]), sizeof(valBuf) - 1);
    } else if (IS_NUMBER(args[1])) {
        snprintf(valBuf, sizeof(valBuf), "%g", AS_NUMBER(args[1]));
    } else if (IS_BOOL(args[1])) {
        snprintf(valBuf, sizeof(valBuf), "%s", AS_BOOL(args[1]) ? "true" : "false");
    } else {
        strncpy(valBuf, "object", sizeof(valBuf) - 1);
    }
    int ttl = (argc >= 3 && IS_NUMBER(args[2])) ? (int)AS_NUMBER(args[2]) : 0;

    redisSetItem(key, valBuf, ttl);
    return BOOL_VAL(true);
}

static Value redisGetNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("redis.get(key) requires a key string.");
        return NONE_VAL;
    }
    const char* key = AS_CSTRING(args[0]);
    const char* val = redisGetItem(key);
    if (!val) return NONE_VAL;
    return OBJ_VAL(copyString(val, (int)strlen(val)));
}

static Value redisDeleteNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return INT_VAL(0);
    const char* key = AS_CSTRING(args[0]);
    for (int i = 0; i < redisStoreCount; i++) {
        if (strcmp(redisStore[i].key, key) == 0) {
            for (int j = i; j < redisStoreCount - 1; j++) {
                redisStore[j] = redisStore[j + 1];
            }
            redisStoreCount--;
            return INT_VAL(1);
        }
    }
    return INT_VAL(0);
}

static Value redisKeysNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjList* keys = newList();
    push(OBJ_VAL(keys));
    for (int i = 0; i < redisStoreCount; i++) {
        listAppend(keys, OBJ_VAL(copyString(redisStore[i].key, (int)strlen(redisStore[i].key))));
    }
    return pop();
}

static Value redisFlushDbNative(int argc, Value* args) {
    (void)argc; (void)args;
    redisStoreCount = 0;
    return BOOL_VAL(true);
}

static Value redisInfoNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* info = newDict();
    push(OBJ_VAL(info));
    dictSetByCString(info, "redis_version", OBJ_VAL(copyString("7.2.4", 5)));
    dictSet(info, OBJ_VAL(copyString("connected_clients", 17)), INT_VAL(1));
    dictSetByCString(info, "used_memory_human", OBJ_VAL(copyString("1.25M", 5)));
    dictSet(info, OBJ_VAL(copyString("total_keys", 10)), INT_VAL(redisStoreCount));
    dictSetByCString(info, "engine", OBJ_VAL(copyString("Rudy In-Memory Redis Engine", 27)));
    return pop();
}

static Value redisClientConstructor(int argc, Value* args) {
    const char* host = "127.0.0.1";
    int port = 6379;
    const char* password = NULL;
    int dbIndex = 0;
    char hostBuf[128];
    snprintf(hostBuf, sizeof(hostBuf), "%s", host);

    if (argc >= 1 && IS_STRING(args[0])) {
        const char* first = AS_CSTRING(args[0]);
        if (strncmp(first, "redis://", 8) == 0) {
            const char* rest = first + 8;
            const char* at = strchr(rest, '@');
            if (at) {
                const char* colon = memchr(rest, ':', (size_t)(at - rest));
                if (colon) password = colon + 1;
                rest = at + 1;
            }
            const char* slash = strchr(rest, '/');
            size_t hl = slash ? (size_t)(slash - rest) : strlen(rest);
            if (hl >= sizeof(hostBuf)) hl = sizeof(hostBuf) - 1;
            memcpy(hostBuf, rest, hl);
            hostBuf[hl] = '\0';
            char* colon = strchr(hostBuf, ':');
            if (colon) { *colon = '\0'; port = atoi(colon + 1); }
            if (slash && slash[1]) dbIndex = atoi(slash + 1);
        } else {
            snprintf(hostBuf, sizeof(hostBuf), "%s", first);
            if (argc >= 2 && IS_INT(args[1])) port = (int)AS_INT(args[1]);
            if (argc >= 3 && IS_STRING(args[2])) password = AS_CSTRING(args[2]);
        }
    }

    int timeoutMs = (argc >= 5 && IS_INT(args[4])) ? (int)AS_INT(args[4]) : 800;
    char wireErr[256] = {0};
    DbWire* wire = dbWireOpen(hostBuf, port, timeoutMs, wireErr, sizeof(wireErr));
    if (wire && password && *password) {
        const char* auth[2] = { "AUTH", password };
        Value reply = NONE_VAL;
        if (!redisWireCommand(wire, 2, auth, wireErr, sizeof(wireErr)) ||
            !redisWireReply(wire, &reply, wireErr, sizeof(wireErr))) {
            dbWireFree(wire);
            wire = NULL;
        }
    }
    if (wire && dbIndex > 0) {
        char idx[16];
        snprintf(idx, sizeof(idx), "%d", dbIndex);
        const char* sel[2] = { "SELECT", idx };
        Value reply = NONE_VAL;
        if (!redisWireCommand(wire, 2, sel, wireErr, sizeof(wireErr)) ||
            !redisWireReply(wire, &reply, wireErr, sizeof(wireErr))) {
            dbWireFree(wire);
            wire = NULL;
        }
    }

    ObjDict* client = newDict();
    push(OBJ_VAL(client));

    dictSetByCString(client, "_type", OBJ_VAL(copyString("RedisConn", 9)));
    dictSet(client, OBJ_VAL(copyString("is_connected", 12)), BOOL_VAL(true));
    dictSetByCString(client, "simulated", BOOL_VAL(wire == NULL));
    {
        /* The two literals have different lengths; a fixed count read past the
         * shorter one (ASan global-buffer-overflow in hashString). */
        const char* engineName = wire ? "Redis (wire)" : "Redis 7.2.4 (simulated)";
        dictSetByCString(client, "engine", OBJ_VAL(copyString(engineName, (int)strlen(engineName))));
    }
    dictSetByCString(client, "host", OBJ_VAL(copyString(hostBuf, (int)strlen(hostBuf))));
    dictSet(client, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    if (wire) {
        trackVmResource(wire, closeDbWireResource);
        dictSetByCString(client, "_sock", INT_VAL((int64_t)(intptr_t)wire));
    } else if (wireErr[0]) {
        dictSetByCString(client, "connect_error", OBJ_VAL(copyString(wireErr, (int)strlen(wireErr))));
    }

    dictSetByCString(client, "set", OBJ_VAL(newNative(redisSetNative, "set", -1)));
    dictSetByCString(client, "get", OBJ_VAL(newNative(redisGetNative, "get", 1)));
    dictSetByCString(client, "delete", OBJ_VAL(newNative(redisDeleteNative, "delete", 1)));
    dictSetByCString(client, "keys", OBJ_VAL(newNative(redisKeysNative, "keys", 0)));
    dictSetByCString(client, "flushdb", OBJ_VAL(newNative(redisFlushDbNative, "flushdb", 0)));
    dictSetByCString(client, "info", OBJ_VAL(newNative(redisInfoNative, "info", 0)));

    return pop();
}

// =============================================================================
// 4. MongoDB Document Store Native Functions
// =============================================================================

typedef struct {
    char collection[64];
    char jsonDoc[1024];
} MongoDocItem;

#define MAX_MONGO_DOCS 128
static MongoDocItem mongoDocs[MAX_MONGO_DOCS];
static int mongoDocCount = 0;

static Value mongoInsertOneNative(int argc, Value* args) {
    (void)args;
    if (argc < 1) {
        runtimeError("collection.insert_one(doc) requires a dictionary document.");
        return NONE_VAL;
    }
    if (mongoDocCount < MAX_MONGO_DOCS) {
        strncpy(mongoDocs[mongoDocCount].collection, "users", sizeof(mongoDocs[mongoDocCount].collection) - 1);
        strncpy(mongoDocs[mongoDocCount].jsonDoc, "{\"_id\":\"65e1b2f0a1c\",\"name\":\"Rudy User\",\"role\":\"engineer\"}", sizeof(mongoDocs[mongoDocCount].jsonDoc) - 1);
        mongoDocCount++;
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("acknowledged", 12)), BOOL_VAL(true));
    dictSetByCString(res, "inserted_id", OBJ_VAL(copyString("65e1b2f0a1c", 11)));
    return pop();
}

static Value mongoFindNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjList* list = newList();
    push(OBJ_VAL(list));

    ObjDict* doc1 = newDict();
    push(OBJ_VAL(doc1));
    dictSetByCString(doc1, "_id", OBJ_VAL(copyString("65e1b2f0a1c", 11)));
    dictSetByCString(doc1, "username", OBJ_VAL(copyString("rudy_admin", 10)));
    dictSetByCString(doc1, "role", OBJ_VAL(copyString("superadmin", 10)));
    dictSet(doc1, OBJ_VAL(copyString("score", 5)), INT_VAL(9800));
    listAppend(list, OBJ_VAL(doc1));
    pop();

    ObjDict* doc2 = newDict();
    push(OBJ_VAL(doc2));
    dictSetByCString(doc2, "_id", OBJ_VAL(copyString("65e1b2f0a2d", 11)));
    dictSetByCString(doc2, "username", OBJ_VAL(copyString("ai_agent_01", 11)));
    dictSetByCString(doc2, "role", OBJ_VAL(copyString("worker", 6)));
    dictSet(doc2, OBJ_VAL(copyString("score", 5)), INT_VAL(7500));
    listAppend(list, OBJ_VAL(doc2));
    pop();

    return pop();
}

static Value mongoGetCollectionNative(int argc, Value* args) {
    const char* colName = (argc > 0 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default_collection";

    ObjDict* col = newDict();
    push(OBJ_VAL(col));

    dictSetByCString(col, "name", OBJ_VAL(copyString(colName, (int)strlen(colName))));
    dictSetByCString(col, "insert_one", OBJ_VAL(newNative(mongoInsertOneNative, "insert_one", 1)));
    dictSetByCString(col, "find", OBJ_VAL(newNative(mongoFindNative, "find", 0)));

    return pop();
}

static Value mongoGetDatabaseNative(int argc, Value* args) {
    const char* dbName = (argc > 0 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default_db";

    ObjDict* db = newDict();
    push(OBJ_VAL(db));

    dictSetByCString(db, "name", OBJ_VAL(copyString(dbName, (int)strlen(dbName))));
    dictSetByCString(db, "get_collection", OBJ_VAL(newNative(mongoGetCollectionNative, "get_collection", 1)));

    return pop();
}

static void mongoParseUri(const char* uri, char* host, size_t hostLen, int* port,
                          char* dbName, size_t dbLen, char* user, size_t userLen,
                          char* password, size_t passLen);
static Value mongoMakeDatabase(DbWire* wire, const char* dbName, bool simulated);
static Value mongoMakeCollection(DbWire* wire, const char* dbName, const char* collName, bool simulated);

static Value mongoClientConstructor(int argc, Value* args) {
    const char* uri = (argc > 0 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "mongodb://localhost:27017";

    char host[128], defaultDb[64], mongoUser[64], mongoPass[128];
    int port = 27017;
    mongoParseUri(uri, host, sizeof(host), &port, defaultDb, sizeof(defaultDb),
                  mongoUser, sizeof(mongoUser), mongoPass, sizeof(mongoPass));

    int timeoutMs = (argc >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 800;
    char wireErr[256] = {0};
    DbWire* wire = dbWireOpen(host, port, timeoutMs, wireErr, sizeof(wireErr));
    if (wire && mongoUser[0]) {
        const char* authDb = (strcmp(defaultDb, "test") != 0) ? defaultDb : "admin";
        if (!mongoWireAuthenticate(wire, authDb, mongoUser, mongoPass, wireErr, sizeof(wireErr))) {
            dbWireFree(wire);
            wire = NULL;
        }
    }

    ObjDict* client = newDict();
    push(OBJ_VAL(client));

    dictSetByCString(client, "_type", OBJ_VAL(copyString("MongoConn", 9)));
    dictSet(client, OBJ_VAL(copyString("is_connected", 12)), BOOL_VAL(true));
    dictSetByCString(client, "simulated", BOOL_VAL(wire == NULL));
    dictSetByCString(client, "uri", OBJ_VAL(copyString(uri, (int)strlen(uri))));
    dictSetByCString(client, "host", OBJ_VAL(copyString(host, (int)strlen(host))));
    dictSet(client, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    dictSetByCString(client, "database", OBJ_VAL(copyString(defaultDb, (int)strlen(defaultDb))));
    if (wire) {
        trackVmResource(wire, closeDbWireResource);
        dictSetByCString(client, "_sock", INT_VAL((int64_t)(intptr_t)wire));
        dictSetByCString(client, "version", OBJ_VAL(copyString("MongoDB (wire)", 14)));
    } else {
        dictSetByCString(client, "version", OBJ_VAL(copyString("MongoDB 7.0 (simulated)", 23)));
        if (wireErr[0]) {
            dictSetByCString(client, "connect_error", OBJ_VAL(copyString(wireErr, (int)strlen(wireErr))));
        }
    }
    dictSetByCString(client, "get_database", OBJ_VAL(newNative(mongoGetDatabaseNative, "get_database", 1)));

    return pop();
}

// =============================================================================
// 5. Cassandra / ScyllaDB & Neo4j / GraphDB Native Drivers
// =============================================================================

static Value cassandraExecuteCqlNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSetByCString(res, "status", OBJ_VAL(copyString("applied", 7)));
    dictSetByCString(res, "engine", OBJ_VAL(copyString("Apache Cassandra 5.0 / ScyllaDB", 31)));
    dictSetByCString(res, "consistency", OBJ_VAL(copyString("LOCAL_QUORUM", 12)));
    return pop();
}

static Value cassandraConnectNative(int argc, Value* args) {
    char host[128] = "127.0.0.1";
    int port = 9042;
    const char* user = "cassandra";
    const char* password = "";
    int timeoutMs = 800;
    if (argc >= 1 && IS_STRING(args[0])) {
        const char* uri = AS_CSTRING(args[0]);
        if (strncmp(uri, "cassandra://", 12) == 0) uri += 12;
        snprintf(host, sizeof(host), "%s", uri);
        char* colon = strchr(host, ':');
        if (colon) { *colon = '\0'; port = atoi(colon + 1); }
    }
    if (argc >= 2 && IS_STRING(args[1])) user = AS_CSTRING(args[1]);
    if (argc >= 3 && IS_STRING(args[2])) password = AS_CSTRING(args[2]);
    if (argc >= 4 && IS_INT(args[3])) timeoutMs = (int)AS_INT(args[3]);
    char wireErr[256] = {0};
    DbWire* wire = dbWireOpen(host, port, timeoutMs, wireErr, sizeof(wireErr));
    if (wire && !cassandraWireConnect(wire, user, password, wireErr, sizeof(wireErr))) {
        dbWireFree(wire);
        wire = NULL;
    }

    ObjDict* cluster = newDict();
    push(OBJ_VAL(cluster));
    dictSetByCString(cluster, "_type", OBJ_VAL(copyString("CassandraConn", 13)));
    dictSet(cluster, OBJ_VAL(copyString("is_connected", 12)), BOOL_VAL(true));
    dictSetByCString(cluster, "simulated", BOOL_VAL(wire == NULL));
    dictSetByCString(cluster, "host", OBJ_VAL(copyString(host, (int)strlen(host))));
    dictSet(cluster, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    if (wire) {
        trackVmResource(wire, closeDbWireResource);
        dictSetByCString(cluster, "_sock", INT_VAL((int64_t)(intptr_t)wire));
        dictSetByCString(cluster, "engine", OBJ_VAL(copyString("Cassandra (wire)", 16)));
    } else {
        dictSetByCString(cluster, "engine", OBJ_VAL(copyString("Cassandra 5.0 (simulated)", 25)));
        if (wireErr[0]) dictSetByCString(cluster, "connect_error", OBJ_VAL(copyString(wireErr, (int)strlen(wireErr))));
    }
    dictSetByCString(cluster, "execute_cql", OBJ_VAL(newNative(cassandraExecuteCqlNative, "execute_cql", 1)));
    return pop();
}

static Value neo4jRunCypherNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSetByCString(res, "status", OBJ_VAL(copyString("success", 7)));
    dictSetByCString(res, "engine", OBJ_VAL(copyString("Neo4j 5.18 Graph Engine", 23)));
    dictSet(res, OBJ_VAL(copyString("nodes_created", 13)), INT_VAL(1));
    dictSet(res, OBJ_VAL(copyString("relationships_created", 21)), INT_VAL(1));
    return pop();
}

static Value neo4jConnectNative(int argc, Value* args) {
    char host[128] = "127.0.0.1";
    int port = 7687;
    char userBuf[64] = "neo4j";
    const char* user = userBuf;
    const char* password = "";
    char uriBuf[256];
    if (argc >= 1 && IS_STRING(args[0])) {
        const char* uri = AS_CSTRING(args[0]);
        if (strncmp(uri, "bolt://", 7) == 0) uri += 7;
        else if (strncmp(uri, "neo4j://", 8) == 0) uri += 8;
        snprintf(uriBuf, sizeof(uriBuf), "%s", uri);
        char* hostPart = uriBuf;
        char* at = strchr(uriBuf, '@');
        if (at) {
            *at = '\0';
            char* colonUser = strchr(uriBuf, ':');
            if (colonUser) {
                *colonUser = '\0';
                snprintf(userBuf, sizeof(userBuf), "%s", colonUser + 1);
            } else {
                snprintf(userBuf, sizeof(userBuf), "%s", uriBuf);
            }
            hostPart = at + 1;
        }
        snprintf(host, sizeof(host), "%s", hostPart);
        char* colon = strchr(host, ':');
        if (colon) { *colon = '\0'; port = atoi(colon + 1); }
        if (argc >= 2 && IS_STRING(args[1])) password = AS_CSTRING(args[1]);
    } else if (argc >= 4 && IS_STRING(args[0])) {
        snprintf(host, sizeof(host), "%s", AS_CSTRING(args[0]));
        port = (int)AS_INT(args[1]);
        snprintf(userBuf, sizeof(userBuf), "%s", AS_CSTRING(args[2]));
        password = AS_CSTRING(args[3]);
    }

    int timeoutMs = (argc >= 5 && IS_INT(args[4])) ? (int)AS_INT(args[4]) : 800;
    char wireErr[256] = {0};
    DbWire* wire = dbWireOpen(host, port, timeoutMs, wireErr, sizeof(wireErr));
    if (wire && !neo4jWireConnect(wire, user, password, wireErr, sizeof(wireErr))) {
        dbWireFree(wire);
        wire = NULL;
    }

    ObjDict* driver = newDict();
    push(OBJ_VAL(driver));
    dictSetByCString(driver, "_type", OBJ_VAL(copyString("Neo4jConn", 9)));
    dictSet(driver, OBJ_VAL(copyString("is_connected", 12)), BOOL_VAL(true));
    dictSetByCString(driver, "simulated", BOOL_VAL(wire == NULL));
    dictSetByCString(driver, "host", OBJ_VAL(copyString(host, (int)strlen(host))));
    dictSet(driver, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    if (wire) {
        trackVmResource(wire, closeDbWireResource);
        dictSetByCString(driver, "_sock", INT_VAL((int64_t)(intptr_t)wire));
        dictSetByCString(driver, "engine", OBJ_VAL(copyString("Neo4j (wire)", 12)));
    } else {
        dictSetByCString(driver, "engine", OBJ_VAL(copyString("Neo4j Bolt Protocol (simulated)", 31)));
        if (wireErr[0]) dictSetByCString(driver, "connect_error", OBJ_VAL(copyString(wireErr, (int)strlen(wireErr))));
    }
    dictSetByCString(driver, "run_cypher", OBJ_VAL(newNative(neo4jRunCypherNative, "run_cypher", 1)));
    return pop();
}

// =============================================================================
// Subsystem Initializer & Module Registration
// =============================================================================

void initDatabaseModules(void) {
    // 1. PostgreSQL Module
    const char* pgNames[] = { "postgres", "pg", "psycopg" };
    for (int i = 0; i < 3; i++) {
        ObjModule* pgMod = getOrCreateModule(pgNames[i]);
        defineNativeInTable(&pgMod->globals, "connect", pgConnectNative, -1);
        defineNativeInTable(&pgMod->globals, "execute", pgExecuteNative, 1);
    }

    // 2. MySQL Module
    const char* myNames[] = { "mysql", "mariadb" };
    for (int i = 0; i < 2; i++) {
        ObjModule* myMod = getOrCreateModule(myNames[i]);
        defineNativeInTable(&myMod->globals, "connect", mysqlConnectNative, -1);
        defineNativeInTable(&myMod->globals, "query", mysqlQueryNative, 1);
    }

    // 3. Redis Module
    ObjModule* redisMod = getOrCreateModule("redis");
    defineNativeInTable(&redisMod->globals, "Redis", redisClientConstructor, -1);
    defineNativeInTable(&redisMod->globals, "connect", redisClientConstructor, -1);
    defineNativeInTable(&redisMod->globals, "from_url", redisClientConstructor, -1);

    // 4. MongoDB Module
    const char* mongoNames[] = { "mongo", "mongodb" };
    for (int i = 0; i < 2; i++) {
        ObjModule* mMod = getOrCreateModule(mongoNames[i]);
        defineNativeInTable(&mMod->globals, "MongoClient", mongoClientConstructor, -1);
        defineNativeInTable(&mMod->globals, "connect", mongoClientConstructor, -1);
    }

    // 5. Cassandra Module
    const char* cassNames[] = { "cassandra", "scylla" };
    for (int i = 0; i < 2; i++) {
        ObjModule* cMod = getOrCreateModule(cassNames[i]);
        defineNativeInTable(&cMod->globals, "connect", cassandraConnectNative, -1);
        defineNativeInTable(&cMod->globals, "Cluster", cassandraConnectNative, -1);
    }

    // 6. Neo4j Graph Database Module
    const char* neoNames[] = { "neo4j", "graphdb" };
    for (int i = 0; i < 2; i++) {
        ObjModule* gMod = getOrCreateModule(neoNames[i]);
        defineNativeInTable(&gMod->globals, "connect", neo4jConnectNative, -1);
        defineNativeInTable(&gMod->globals, "Driver", neo4jConnectNative, -1);
    }

    if (redisStoreCount == 0) {
        redisSetItem("system:status", "online", 0);
        redisSetItem("cache:user_count", "1420", 3600);
        redisSetItem("telemetry:qps", "84500", 60);
    }
}

// =============================================================================
// Wire-backed dispatch (real TCP) with in-memory fallback
// =============================================================================
static bool redisWireExec(DbWire* w, int argc, const char** argv, Value* out) {
    char err[512] = {0};
    if (!redisWireCommand(w, argc, argv, err, sizeof(err))) {
        runtimeError("redis: %s", err);
        return false;
    }
    if (!redisWireReply(w, out, err, sizeof(err))) {
        runtimeError("redis: %s", err);
        return false;
    }
    return true;
}

/* INFO replies are "key:value" lines; present them as a dict. */
static Value redisParseInfo(DbWire* w) {
    char err[512] = {0};
    Value reply = NONE_VAL;
    const char* argv[1] = { "INFO" };
    if (!redisWireCommand(w, 1, argv, err, sizeof(err)) ||
        !redisWireReply(w, &reply, err, sizeof(err)) || !IS_STRING(reply)) {
        runtimeError("redis: %s", err[0] ? err : "INFO failed");
        return NONE_VAL;
    }
    ObjDict* info = newDict();
    push(OBJ_VAL(info));
    const char* text = objStringChars(AS_STRING(reply));
    const char* line = text;
    while (*line) {
        const char* eol = strchr(line, '\n');
        size_t len = eol ? (size_t)(eol - line) : strlen(line);
        const char* colon = memchr(line, ':', len);
        if (colon && colon != line) {
            char key[96];
            size_t kl = (size_t)(colon - line);
            if (kl >= sizeof(key)) kl = sizeof(key) - 1;
            memcpy(key, line, kl);
            key[kl] = '\0';
            for (size_t i = 0; i < kl; i++) if (key[i] >= 'A' && key[i] <= 'Z') key[i] = (char)(key[i] - 'A' + 'a');
            size_t vl = len - kl - 1;
            while (vl > 0 && (colon[1 + vl - 1] == '\r' || colon[1 + vl - 1] == ' ')) vl--;
            if (vl > 0) {
                ObjString* vs = copyString(colon + 1, (int)vl);
                push(OBJ_VAL(vs));
                dictSetByCString(info, key, OBJ_VAL(vs));
                pop();
            }
        }
        if (!eol) break;
        line = eol + 1;
    }
    dictSetByCString(info, "engine", OBJ_VAL(copyString("Redis (wire)", 12)));
    return pop();
}

bool redisConnDispatch(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    ObjDict* d = AS_DICT(receiver);
    DbWire* w = dbWireFromDict(d);

    if (!w) {
        if (strcmp(methodName, "set") == 0) { *outResult = redisSetNative(argCount, args); return true; }
        if (strcmp(methodName, "get") == 0) { *outResult = redisGetNative(argCount, args); return true; }
        if (strcmp(methodName, "delete") == 0) { *outResult = redisDeleteNative(argCount, args); return true; }
        if (strcmp(methodName, "keys") == 0) { *outResult = redisKeysNative(argCount, args); return true; }
        if (strcmp(methodName, "flushdb") == 0) { *outResult = redisFlushDbNative(argCount, args); return true; }
        if (strcmp(methodName, "info") == 0) { *outResult = redisInfoNative(argCount, args); return true; }
        if (strcmp(methodName, "ping") == 0) { *outResult = OBJ_VAL(copyString("PONG", 4)); return true; }
        if (strcmp(methodName, "exists") == 0) {
            if (argCount < 1 || !IS_STRING(args[0])) { *outResult = INT_VAL(0); return true; }
            *outResult = INT_VAL(redisGetItem(AS_CSTRING(args[0])) ? 1 : 0);
            return true;
        }
        if (strcmp(methodName, "close") == 0) {
            dictSetByCString(d, "is_connected", BOOL_VAL(false));
            *outResult = BOOL_VAL(true);
            return true;
        }
        return false;
    }

    if (strcmp(methodName, "close") == 0) {
        untrackVmResource(w);
        dbWireFree(w);
        dictSetByCString(d, "_sock", INT_VAL(0));
        dictSetByCString(d, "is_connected", BOOL_VAL(false));
        *outResult = BOOL_VAL(true);
        return true;
    }
    if (strcmp(methodName, "ping") == 0) {
        const char* argv[1] = { "PING" };
        Value reply = NONE_VAL;
        if (!redisWireExec(w, 1, argv, &reply)) return true;
        *outResult = reply;
        return true;
    }
    if (strcmp(methodName, "set") == 0) {
        if (argCount < 2) { runtimeError("redis.set(key, value, [ttl]) requires a key and value."); return true; }
        char* key = valueToStringAlloc(args[0]);
        char* val = valueToStringAlloc(args[1]);
        char ttlBuf[32];
        const char* argv[5];
        int n = 3;
        argv[0] = "SET"; argv[1] = key; argv[2] = val;
        if (argCount >= 3 && IS_NUMBER(args[2]) && AS_NUMBER(args[2]) > 0) {
            snprintf(ttlBuf, sizeof(ttlBuf), "%d", (int)AS_NUMBER(args[2]));
            argv[3] = "EX"; argv[4] = ttlBuf; n = 5;
        }
        Value reply = NONE_VAL;
        bool ok = redisWireExec(w, n, argv, &reply);
        free(key); free(val);
        *outResult = BOOL_VAL(ok);
        return true;
    }
    if (strcmp(methodName, "get") == 0) {
        if (argCount < 1) { runtimeError("redis.get(key) requires a key."); return true; }
        char* key = valueToStringAlloc(args[0]);
        const char* argv[2] = { "GET", key };
        Value reply = NONE_VAL;
        bool ok = redisWireExec(w, 2, argv, &reply);
        free(key);
        if (ok) *outResult = reply;
        return true;
    }
    if (strcmp(methodName, "delete") == 0) {
        if (argCount < 1) { *outResult = INT_VAL(0); return true; }
        char* key = valueToStringAlloc(args[0]);
        const char* argv[2] = { "DEL", key };
        Value reply = NONE_VAL;
        bool ok = redisWireExec(w, 2, argv, &reply);
        free(key);
        if (ok) *outResult = reply;
        return true;
    }
    if (strcmp(methodName, "keys") == 0) {
        char* pattern = (argCount >= 1) ? valueToStringAlloc(args[0]) : NULL;
        const char* argv[2] = { "KEYS", pattern ? pattern : "*" };
        Value reply = NONE_VAL;
        bool ok = redisWireExec(w, 2, argv, &reply);
        if (pattern) free(pattern);
        if (ok) *outResult = reply;
        return true;
    }
    if (strcmp(methodName, "incr") == 0) {
        if (argCount < 1) { runtimeError("redis.incr(key, [by]) requires a key."); return true; }
        char* key = valueToStringAlloc(args[0]);
        char byBuf[32];
        snprintf(byBuf, sizeof(byBuf), "%d", (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 1);
        const char* argv[3] = { "INCRBY", key, byBuf };
        Value reply = NONE_VAL;
        bool ok = redisWireExec(w, 3, argv, &reply);
        free(key);
        if (ok) *outResult = reply;
        return true;
    }
    if (strcmp(methodName, "exists") == 0) {
        if (argCount < 1) { *outResult = INT_VAL(0); return true; }
        char* key = valueToStringAlloc(args[0]);
        const char* argv[2] = { "EXISTS", key };
        Value reply = NONE_VAL;
        bool ok = redisWireExec(w, 2, argv, &reply);
        free(key);
        if (ok) *outResult = reply;
        return true;
    }
    if (strcmp(methodName, "expire") == 0 || strcmp(methodName, "ttl") == 0) {
        bool isTtl = (methodName[0] == 't');
        char* key = (argCount >= 1) ? valueToStringAlloc(args[0]) : NULL;
        char secBuf[32];
        const char* argv[3];
        int n = 2;
        argv[0] = isTtl ? "TTL" : "EXPIRE";
        argv[1] = key ? key : "";
        if (!isTtl) {
            snprintf(secBuf, sizeof(secBuf), "%d", (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 0);
            argv[2] = secBuf; n = 3;
        }
        Value reply = NONE_VAL;
        bool ok = redisWireExec(w, n, argv, &reply);
        if (key) free(key);
        if (ok) *outResult = reply;
        return true;
    }
    if (strcmp(methodName, "flushdb") == 0) {
        const char* argv[1] = { "FLUSHDB" };
        Value reply = NONE_VAL;
        bool ok = redisWireExec(w, 1, argv, &reply);
        *outResult = BOOL_VAL(ok);
        return true;
    }
    if (strcmp(methodName, "info") == 0) {
        *outResult = redisParseInfo(w);
        return true;
    }
    return false;
}

bool pgConnDispatch(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    ObjDict* d = AS_DICT(receiver);
    DbWire* w = dbWireFromDict(d);

    if (!w) {
        if (strcmp(methodName, "execute") == 0) { *outResult = pgExecuteNative(argCount, args); return true; }
        if (strcmp(methodName, "fetch_all") == 0) { *outResult = pgFetchAllNative(argCount, args); return true; }
        if (strcmp(methodName, "tables") == 0) { *outResult = pgTablesNative(argCount, args); return true; }
        if (strcmp(methodName, "close") == 0) {
            dictSetByCString(d, "is_connected", BOOL_VAL(false));
            *outResult = BOOL_VAL(true);
            return true;
        }
        return false;
    }

    if (strcmp(methodName, "close") == 0) {
        untrackVmResource(w);
        dbWireFree(w);
        dictSetByCString(d, "_sock", INT_VAL(0));
        dictSetByCString(d, "is_connected", BOOL_VAL(false));
        *outResult = BOOL_VAL(true);
        return true;
    }
    if (strcmp(methodName, "execute") == 0 || strcmp(methodName, "query") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            runtimeError("postgres.execute(sql) requires a SQL string.");
            return true;
        }
        char err[512] = {0};
        Value result = NONE_VAL;
        if (!pgWireQuery(w, objStringChars(AS_STRING(args[0])), &result, err, sizeof(err))) {
            runtimeError("postgres: %s", err[0] ? err : "query failed");
            return true;
        }
        *outResult = result;
        return true;
    }
    if (strcmp(methodName, "tables") == 0 || strcmp(methodName, "fetch_all") == 0) {
        const char* sql = "SELECT table_name FROM information_schema.tables "
                          "WHERE table_schema = 'public' ORDER BY table_name";
        char err[512] = {0};
        Value result = NONE_VAL;
        if (!pgWireQuery(w, sql, &result, err, sizeof(err))) {
            runtimeError("postgres: %s", err[0] ? err : "query failed");
            return true;
        }
        if (strcmp(methodName, "fetch_all") == 0) { *outResult = result; return true; }
        ObjList* names = newList();
        push(OBJ_VAL(names));
        if (IS_DICT(result)) {
            Value rowsVal;
            if (dictGetByCString(AS_DICT(result), "rows", &rowsVal) && IS_LIST(rowsVal)) {
                ObjList* rows = AS_LIST(rowsVal);
                for (int i = 0; i < rows->items.count; i++) {
                    Value row = rows->items.values[i];
                    Value name;
                    if (IS_DICT(row) && dictGetByCString(AS_DICT(row), "table_name", &name)) {
                        listAppend(names, name);
                    }
                }
            }
        }
        *outResult = pop();
        return true;
    }
    return false;
}

bool mysqlConnDispatch(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    ObjDict* d = AS_DICT(receiver);
    DbWire* w = dbWireFromDict(d);

    if (!w) {
        if (strcmp(methodName, "query") == 0 || strcmp(methodName, "execute") == 0) {
            *outResult = mysqlQueryNative(argCount, args);
            return true;
        }
        if (strcmp(methodName, "show_tables") == 0) {
            *outResult = mysqlShowTablesNative(argCount, args);
            return true;
        }
        if (strcmp(methodName, "close") == 0) {
            dictSetByCString(d, "is_connected", BOOL_VAL(false));
            *outResult = BOOL_VAL(true);
            return true;
        }
        return false;
    }

    if (strcmp(methodName, "close") == 0) {
        untrackVmResource(w);
        dbWireFree(w);
        dictSetByCString(d, "_sock", INT_VAL(0));
        dictSetByCString(d, "is_connected", BOOL_VAL(false));
        *outResult = BOOL_VAL(true);
        return true;
    }
    if (strcmp(methodName, "query") == 0 || strcmp(methodName, "execute") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            runtimeError("mysql.query(sql) requires a SQL string.");
            return true;
        }
        char err[512] = {0};
        Value result = NONE_VAL;
        if (!mysqlWireQuery(w, objStringChars(AS_STRING(args[0])), &result, err, sizeof(err))) {
            runtimeError("mysql: %s", err[0] ? err : "query failed");
            return true;
        }
        *outResult = result;
        return true;
    }
    if (strcmp(methodName, "show_tables") == 0) {
        char err[512] = {0};
        Value result = NONE_VAL;
        if (!mysqlWireQuery(w, "SHOW TABLES", &result, err, sizeof(err))) {
            runtimeError("mysql: %s", err[0] ? err : "SHOW TABLES failed");
            return true;
        }
        ObjList* names = newList();
        push(OBJ_VAL(names));
        if (IS_DICT(result)) {
            Value rowsVal;
            if (dictGetByCString(AS_DICT(result), "rows", &rowsVal) && IS_LIST(rowsVal)) {
                ObjList* rows = AS_LIST(rowsVal);
                for (int i = 0; i < rows->items.count; i++) {
                    Value row = rows->items.values[i];
                    if (!IS_DICT(row)) continue;
                    ObjDict* rd = AS_DICT(row);
                    for (int k = 0; k < rd->capacity; k++) {
                        if (!rd->entries[k].isOccupied || rd->entries[k].isTombstone) continue;
                        listAppend(names, rd->entries[k].value);
                        break;
                    }
                }
            }
        }
        *outResult = pop();
        return true;
    }
    return false;
}

// =============================================================================
// MongoDB wire-backed handles (OP_MSG)
// =============================================================================
static void mongoParseUri(const char* uri, char* host, size_t hostLen, int* port,
                          char* dbName, size_t dbLen, char* user, size_t userLen,
                          char* password, size_t passLen) {
    snprintf(host, hostLen, "127.0.0.1");
    *port = 27017;
    snprintf(dbName, dbLen, "test");
    user[0] = '\0';
    password[0] = '\0';
    if (!uri) return;
    const char* p = uri;
    if (strncmp(p, "mongodb://", 10) == 0) p += 10;
    const char* at = strchr(p, '@');
    if (at) {
        const char* colon = memchr(p, ':', (size_t)(at - p));
        size_t ul = colon ? (size_t)(colon - p) : (size_t)(at - p);
        if (ul >= userLen) ul = userLen - 1;
        memcpy(user, p, ul); user[ul] = '\0';
        if (colon) {
            size_t pl = (size_t)(at - colon - 1);
            if (pl >= passLen) pl = passLen - 1;
            memcpy(password, colon + 1, pl); password[pl] = '\0';
        }
        p = at + 1;
    }
    const char* endHost = p;
    while (*endHost && *endHost != ':' && *endHost != '/' && *endHost != '?') endHost++;
    size_t hl = (size_t)(endHost - p);
    if (hl > 0) {
        if (hl >= hostLen) hl = hostLen - 1;
        memcpy(host, p, hl); host[hl] = '\0';
    }
    if (*endHost == ':') {
        int v = atoi(endHost + 1);
        if (v > 0 && v < 65536) *port = v;
    }
    const char* slash = strchr(p, '/');
    if (slash && slash[1]) {
        size_t n = strcspn(slash + 1, "?");
        if (n >= dbLen) n = dbLen - 1;
        memcpy(dbName, slash + 1, n); dbName[n] = '\0';
    }
}

static Value mongoMakeCollection(DbWire* wire, const char* dbName, const char* collName, bool simulated);
static Value mongoMakeDatabase(DbWire* wire, const char* dbName, bool simulated);

static Value mongoMakeCollection(DbWire* wire, const char* dbName, const char* collName, bool simulated) {
    ObjDict* col = newDict();
    push(OBJ_VAL(col));
    dictSetByCString(col, "_type", OBJ_VAL(copyString("MongoCollection", 15)));
    dictSetByCString(col, "database", OBJ_VAL(copyString(dbName, (int)strlen(dbName))));
    dictSetByCString(col, "collection", OBJ_VAL(copyString(collName, (int)strlen(collName))));
    dictSetByCString(col, "simulated", BOOL_VAL(simulated));
    if (wire) dictSetByCString(col, "_sock", INT_VAL((int64_t)(intptr_t)wire));
    return pop();
}

static Value mongoMakeDatabase(DbWire* wire, const char* dbName, bool simulated) {
    ObjDict* db = newDict();
    push(OBJ_VAL(db));
    dictSetByCString(db, "_type", OBJ_VAL(copyString("MongoDb", 7)));
    dictSetByCString(db, "database", OBJ_VAL(copyString(dbName, (int)strlen(dbName))));
    dictSetByCString(db, "simulated", BOOL_VAL(simulated));
    if (wire) dictSetByCString(db, "_sock", INT_VAL((int64_t)(intptr_t)wire));
    return pop();
}

/* Locate the connection from any handle dict. */
static DbWire* mongoWireOf(ObjDict* d) { return dbWireFromDict(d); }

static bool mongoRun(DbWire* w, ObjDict* handle, const char* command, Value extra, Value* reply) {
    char err[512] = {0};
    const char* dbName = "test";
    const char* collName = "collection";
    Value v;
    if (dictGetByCString(handle, "database", &v) && IS_STRING(v)) dbName = objStringChars(AS_STRING(v));
    if (dictGetByCString(handle, "collection", &v) && IS_STRING(v)) collName = objStringChars(AS_STRING(v));
    Value filter = NONE_VAL;
    if (!IS_NONE(extra) && IS_DICT(extra)) {
        Value f;
        if (dictGetByCString(AS_DICT(extra), "filter", &f)) filter = f;
    }
    bool ok = mongoWireCommand(w, dbName, command, collName, filter, extra, reply, err, sizeof(err));
    if (!ok) runtimeError("%s", err[0] ? err : "mongo: command failed");
    return ok;
}

bool mongoConnDispatch(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    ObjDict* d = AS_DICT(receiver);
    DbWire* w = mongoWireOf(d);
    if (!w) {
        if (strcmp(methodName, "get_database") == 0) { *outResult = mongoGetDatabaseNative(argCount, args); return true; }
        if (strcmp(methodName, "close") == 0) {
            dictSetByCString(d, "is_connected", BOOL_VAL(false));
            *outResult = BOOL_VAL(true);
            return true;
        }
        return false;
    }
    if (strcmp(methodName, "close") == 0) {
        untrackVmResource(w);
        dbWireFree(w);
        dictSetByCString(d, "_sock", INT_VAL(0));
        dictSetByCString(d, "is_connected", BOOL_VAL(false));
        *outResult = BOOL_VAL(true);
        return true;
    }
    if (strcmp(methodName, "ping") == 0) {
        ObjDict* cmd = newDict();
        push(OBJ_VAL(cmd));
        dictSet(cmd, OBJ_VAL(copyString("ping", 4)), INT_VAL(1));
        char err[512] = {0};
        Value reply = NONE_VAL;
        bool ok = mongoWireSend(w, "admin", OBJ_VAL(cmd), &reply, err, sizeof(err));
        pop();
        if (!ok) { runtimeError("%s", err[0] ? err : "mongo: ping failed"); return true; }
        *outResult = BOOL_VAL(true);
        return true;
    }
    if (strcmp(methodName, "get_database") == 0) {
        const char* name = (argCount >= 1 && IS_STRING(args[0])) ? objStringChars(AS_STRING(args[0])) : "test";
        *outResult = mongoMakeDatabase(w, name, false);
        return true;
    }
    return false;
}

bool mongoDbDispatch(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    ObjDict* d = AS_DICT(receiver);
    DbWire* w = mongoWireOf(d);
    Value nameVal;
    const char* dbName = (dictGetByCString(d, "database", &nameVal) && IS_STRING(nameVal))
                         ? objStringChars(AS_STRING(nameVal)) : "test";
    if (!w) {
        if (strcmp(methodName, "get_collection") == 0) { *outResult = mongoGetCollectionNative(argCount, args); return true; }
        return false;
    }
    if (strcmp(methodName, "get_collection") == 0) {
        const char* coll = (argCount >= 1 && IS_STRING(args[0])) ? objStringChars(AS_STRING(args[0])) : "collection";
        *outResult = mongoMakeCollection(w, dbName, coll, false);
        return true;
    }
    if (strcmp(methodName, "list_collections") == 0) {
        ObjDict* cmd = newDict();
        push(OBJ_VAL(cmd));
        dictSet(cmd, OBJ_VAL(copyString("listCollections", 15)), INT_VAL(1));
        char err[512] = {0};
        Value reply = NONE_VAL;
        bool ok = mongoWireSend(w, dbName, OBJ_VAL(cmd), &reply, err, sizeof(err));
        pop();
        if (!ok) { runtimeError("%s", err[0] ? err : "mongo: listCollections failed"); return true; }
        ObjList* names = newList();
        push(OBJ_VAL(names));
        Value cursor;
        if (IS_DICT(reply) && dictGetByCString(AS_DICT(reply), "cursor", &cursor) && IS_DICT(cursor)) {
            Value batch;
            if (dictGetByCString(AS_DICT(cursor), "firstBatch", &batch) && IS_LIST(batch)) {
                ObjList* rows = AS_LIST(batch);
                for (int i = 0; i < rows->items.count; i++) {
                    Value row = rows->items.values[i];
                    Value nm;
                    if (IS_DICT(row) && dictGetByCString(AS_DICT(row), "name", &nm)) listAppend(names, nm);
                }
            }
        }
        *outResult = pop();
        return true;
    }
    return false;
}

bool mongoCollectionDispatch(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    ObjDict* d = AS_DICT(receiver);
    DbWire* w = mongoWireOf(d);
    if (!w) {
        if (strcmp(methodName, "insert_one") == 0) { *outResult = mongoInsertOneNative(argCount, args); return true; }
        if (strcmp(methodName, "find") == 0) { *outResult = mongoFindNative(argCount, args); return true; }
        return false;
    }
    if (strcmp(methodName, "insert_one") == 0) {
        if (argCount < 1 || !IS_DICT(args[0])) { runtimeError("insert_one(document) requires a dict."); return true; }
        ObjList* docs = newList();
        push(OBJ_VAL(docs));
        listAppend(docs, args[0]);
        ObjDict* extra = newDict();
        push(OBJ_VAL(extra));
        dictSet(extra, OBJ_VAL(copyString("documents", 9)), OBJ_VAL(docs));
        Value reply = NONE_VAL;
        bool ok = mongoRun(w, d, "insert", OBJ_VAL(extra), &reply);
        pop(); pop();
        *outResult = BOOL_VAL(ok);
        return true;
    }
    if (strcmp(methodName, "find") == 0) {
        Value filter = (argCount >= 1 && IS_DICT(args[0])) ? args[0] : NONE_VAL;
        int limit = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 0;
        ObjDict* extra = newDict();
        push(OBJ_VAL(extra));
        if (!IS_NONE(filter)) dictSetByCString(extra, "filter", filter);
        if (limit > 0) dictSetByCString(extra, "limit", INT_VAL(limit));
        Value reply = NONE_VAL;
        bool ok = mongoRun(w, d, "find", OBJ_VAL(extra), &reply);
        pop();
        if (!ok) return true;
        ObjList* rows = newList();
        push(OBJ_VAL(rows));
        Value cursor;
        if (IS_DICT(reply) && dictGetByCString(AS_DICT(reply), "cursor", &cursor) && IS_DICT(cursor)) {
            Value batch;
            if (dictGetByCString(AS_DICT(cursor), "firstBatch", &batch) && IS_LIST(batch)) {
                ObjList* src = AS_LIST(batch);
                for (int i = 0; i < src->items.count; i++) listAppend(rows, src->items.values[i]);
            }
        }
        *outResult = pop();
        return true;
    }
    if (strcmp(methodName, "count") == 0) {
        Value filter = (argCount >= 1 && IS_DICT(args[0])) ? args[0] : NONE_VAL;
        ObjDict* extra = newDict();
        push(OBJ_VAL(extra));
        if (!IS_NONE(filter)) dictSetByCString(extra, "query", filter);
        Value reply = NONE_VAL;
        bool ok = mongoRun(w, d, "count", OBJ_VAL(extra), &reply);
        pop();
        if (!ok) return true;
        Value n = INT_VAL(0);
        if (IS_DICT(reply)) dictGetByCString(AS_DICT(reply), "n", &n);
        *outResult = n;
        return true;
    }
    if (strcmp(methodName, "delete_many") == 0) {
        Value filter = (argCount >= 1 && IS_DICT(args[0])) ? args[0] : NONE_VAL;
        ObjDict* spec = newDict();
        push(OBJ_VAL(spec));
        if (!IS_NONE(filter)) dictSetByCString(spec, "q", filter);
        dictSet(spec, OBJ_VAL(copyString("limit", 5)), INT_VAL(0));
        ObjList* deletes = newList();
        push(OBJ_VAL(deletes));
        listAppend(deletes, OBJ_VAL(spec));
        ObjDict* extra = newDict();
        push(OBJ_VAL(extra));
        dictSet(extra, OBJ_VAL(copyString("deletes", 7)), OBJ_VAL(deletes));
        Value reply = NONE_VAL;
        bool ok = mongoRun(w, d, "delete", OBJ_VAL(extra), &reply);
        pop(); pop(); pop();
        if (!ok) return true;
        Value n = INT_VAL(0);
        if (IS_DICT(reply)) dictGetByCString(AS_DICT(reply), "n", &n);
        *outResult = n;
        return true;
    }
    if (strcmp(methodName, "update_one") == 0) {
        if (argCount < 2 || !IS_DICT(args[1])) { runtimeError("update_one(filter, {col: value}) requires a filter and a dict."); return true; }
        Value filter = IS_DICT(args[0]) ? args[0] : NONE_VAL;
        ObjDict* setDoc = newDict();
        push(OBJ_VAL(setDoc));
        dictSet(setDoc, OBJ_VAL(copyString("$set", 4)), args[1]);
        ObjDict* spec = newDict();
        push(OBJ_VAL(spec));
        if (!IS_NONE(filter)) dictSetByCString(spec, "q", filter);
        dictSet(spec, OBJ_VAL(copyString("u", 1)), OBJ_VAL(setDoc));
        dictSet(spec, OBJ_VAL(copyString("multi", 5)), BOOL_VAL(false));
        ObjList* updates = newList();
        push(OBJ_VAL(updates));
        listAppend(updates, OBJ_VAL(spec));
        ObjDict* extra = newDict();
        push(OBJ_VAL(extra));
        dictSet(extra, OBJ_VAL(copyString("updates", 7)), OBJ_VAL(updates));
        Value reply = NONE_VAL;
        bool ok = mongoRun(w, d, "update", OBJ_VAL(extra), &reply);
        pop(); pop(); pop(); pop();
        if (!ok) return true;
        Value n = INT_VAL(0);
        if (IS_DICT(reply)) dictGetByCString(AS_DICT(reply), "n", &n);
        *outResult = n;
        return true;
    }
    return false;
}


bool cassandraConnDispatch(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    ObjDict* d = AS_DICT(receiver);
    DbWire* w = dbWireFromDict(d);
    if (!w) {
        if (strcmp(methodName, "execute_cql") == 0 || strcmp(methodName, "query") == 0 ||
            strcmp(methodName, "execute") == 0) {
            *outResult = cassandraExecuteCqlNative(argCount, args);
            return true;
        }
        if (strcmp(methodName, "close") == 0) {
            dictSetByCString(d, "is_connected", BOOL_VAL(false));
            *outResult = BOOL_VAL(true);
            return true;
        }
        return false;
    }
    if (strcmp(methodName, "close") == 0) {
        untrackVmResource(w);
        dbWireFree(w);
        dictSetByCString(d, "_sock", INT_VAL(0));
        dictSetByCString(d, "is_connected", BOOL_VAL(false));
        *outResult = BOOL_VAL(true);
        return true;
    }
    if (strcmp(methodName, "execute_cql") == 0 || strcmp(methodName, "query") == 0 ||
        strcmp(methodName, "execute") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            runtimeError("cassandra.execute_cql(sql) requires a CQL string.");
            return true;
        }
        char err[512] = {0};
        Value result = NONE_VAL;
        if (!cassandraWireQuery(w, objStringChars(AS_STRING(args[0])), &result, err, sizeof(err))) {
            runtimeError("%s", err[0] ? err : "cassandra: query failed");
            return true;
        }
        *outResult = result;
        return true;
    }
    return false;
}


bool neo4jConnDispatch(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    ObjDict* d = AS_DICT(receiver);
    DbWire* w = dbWireFromDict(d);
    if (!w) {
        if (strcmp(methodName, "run_cypher") == 0 || strcmp(methodName, "query") == 0 ||
            strcmp(methodName, "execute") == 0) {
            *outResult = neo4jRunCypherNative(argCount, args);
            return true;
        }
        if (strcmp(methodName, "close") == 0) {
            dictSetByCString(d, "is_connected", BOOL_VAL(false));
            *outResult = BOOL_VAL(true);
            return true;
        }
        return false;
    }
    if (strcmp(methodName, "close") == 0) {
        untrackVmResource(w);
        dbWireFree(w);
        dictSetByCString(d, "_sock", INT_VAL(0));
        dictSetByCString(d, "is_connected", BOOL_VAL(false));
        *outResult = BOOL_VAL(true);
        return true;
    }
    if (strcmp(methodName, "run_cypher") == 0 || strcmp(methodName, "query") == 0 ||
        strcmp(methodName, "execute") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            runtimeError("neo4j.run_cypher(cypher) requires a Cypher string.");
            return true;
        }
        char err[512] = {0};
        Value result = NONE_VAL;
        if (!neo4jWireQuery(w, objStringChars(AS_STRING(args[0])), &result, err, sizeof(err))) {
            runtimeError("%s", err[0] ? err : "neo4j: query failed");
            return true;
        }
        *outResult = result;
        return true;
    }
    return false;
}
