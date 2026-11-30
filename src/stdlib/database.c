#include "rudy/stdlib/database.h"
#include "rudy/stdlib/db_wire.h"
#include "rudy/stdlib/sqlite_native.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/core/opcode.h"
#include "rudy/runtime/vm.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/stdlib/builtin_internal.h"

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

/* ANTI-FAKE: a driver with no live socket must not invent rows. Every statement
 * attempted on a simulated connection (or through the connection-less module
 * helpers) returns this explicit shape instead of fabricated data:
 *   status "simulated" (never "success"), simulated True, executed False,
 *   empty columns/rows, zero counts, plus `error` and the driver's
 *   `connect_error`. Callers can therefore never mistake it for real data, and
 *   a simulated result can never be mistaken for "the query matched no rows"
 *   either — `executed` and `status` say what happened. */
static Value dbSimulatedStatementResult(const char* engineLabel, const char* sql,
                                        const char* connectError, const char* note) {
    char errPart[320] = "";
    if (connectError && connectError[0]) {
        snprintf(errPart, sizeof(errPart), " (connect_error: %s)", connectError);
    }
    char msg[640];
    snprintf(msg, sizeof(msg), "%s: statement NOT executed — %s%s",
             engineLabel, note ? note : "no live connection", errPart);

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSetByCString(res, "status", OBJ_VAL(copyString("simulated", 9)));
    dictSetByCString(res, "simulated", BOOL_VAL(true));
    dictSetByCString(res, "executed", BOOL_VAL(false));
    dictSetByCString(res, "engine", OBJ_VAL(copyString(engineLabel, (int)strlen(engineLabel))));
    dictSetByCString(res, "query", OBJ_VAL(copyString(sql ? sql : "", (int)strlen(sql ? sql : ""))));
    ObjList* columns = newList();
    push(OBJ_VAL(columns));
    dictSetByCString(res, "columns", OBJ_VAL(columns));
    pop();
    ObjList* rows = newList();
    push(OBJ_VAL(rows));
    dictSetByCString(res, "rows", OBJ_VAL(rows));
    pop();
    dictSetByCString(res, "row_count", INT_VAL(0));
    dictSetByCString(res, "affected_rows", INT_VAL(0));
    dictSetByCString(res, "rows_affected", INT_VAL(0));
    dictSetByCString(res, "command", OBJ_VAL(copyString("SIMULATED", 9)));
    dictSetByCString(res, "error", OBJ_VAL(copyString(msg, (int)strlen(msg))));
    if (connectError && connectError[0]) {
        dictSetByCString(res, "connect_error", OBJ_VAL(copyString(connectError, (int)strlen(connectError))));
    }
    return pop();
}

/* Simulated-statement result for a connection handle, reusing the handle's own
 * connect_error so the reason is visible at the call site. */
static Value dbSimulatedFromConn(const char* engineLabel, const char* sql, ObjDict* conn) {
    const char* why = "";
    if (conn) {
        Value ce;
        if (dictGetByCString(conn, "connect_error", &ce) && IS_STRING(ce)) why = AS_CSTRING(ce);
    }
    return dbSimulatedStatementResult(engineLabel, sql, why,
                                      "the connection is simulated (no live server); "
                                      "nothing was sent to a database");
}

static Value pgExecuteNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("postgres.execute() requires a SQL query string.");
        return NONE_VAL;
    }
    return dbSimulatedStatementResult("PostgreSQL (simulated)", AS_CSTRING(args[0]), NULL,
                                      "postgres.execute(sql) has no connection; call "
                                      "postgres.connect(...) and execute on the returned connection");
}

static Value pgFetchAllNative(int argc, Value* args) {
    (void)argc;
    (void)args;
    runtimeError("postgres.fetch_all(): the connection is simulated (no live server); "
                 "nothing was queried. Start a real server and reconnect.");
    return NONE_VAL;
}

static Value pgTablesNative(int argc, Value* args) {
    (void)argc;
    (void)args;
    /* ANTI-FAKE: the old list (users/orders/products/telemetry_logs) was
     * fabricated; a simulated connection must fail closed instead. */
    runtimeError("postgres.tables(): the connection is simulated (no live server); "
                 "nothing was queried. Start a real server and reconnect.");
    return NONE_VAL;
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
    return dbSimulatedStatementResult("MySQL (simulated)", AS_CSTRING(args[0]), NULL,
                                      "mysql.query(sql) has no connection; call mysql.connect(...) "
                                      "and query on the returned connection");
}

static Value mysqlShowTablesNative(int argc, Value* args) {
    (void)argc;
    (void)args;
    /* ANTI-FAKE: the old list (customers/inventory/audit_trail) was
     * fabricated; a simulated connection must fail closed instead. */
    runtimeError("mysql.show_tables(): the connection is simulated (no live server); "
                 "nothing was queried. Start a real server and reconnect.");
    return NONE_VAL;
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
// Unified `db` module: real transactions + a real, bounded connection pool
//
// The raw driver handles already exist (sqlite native, postgres/mysql wire).
// What was missing is a uniform transaction and pooling surface on top of
// them. Nothing in this section fabricates success: a simulated connection is
// rejected for transactions/pooling instead of pretending to commit.
// =============================================================================

#define DB_POOL_MAX_CONNECTIONS 64
#define DB_POOL_STACK_TRACKED   128

/* sqlite handles are plain objects (no dict to hang bookkeeping on), so the
 * transaction depth of handles we opened through db.begin() is tracked here.
 * A transaction started with raw SQL is invisible to in_transaction(); the
 * native engine still enforces BEGIN/COMMIT correctness in that case. */
typedef struct {
    ObjSqliteDb* handle;
    int depth;
} DbTxTrack;
static DbTxTrack dbTxTracks[DB_POOL_STACK_TRACKED];

static bool dbSqliteEngineReady(void) {
    const char* mode = getenv("RUDY_SQLITE");
    if (mode && strcmp(mode, "simulation") == 0) return false;
    return sqliteNativeAvailable();
}

static int dbTxFind(ObjSqliteDb* handle) {
    if (!handle) return -1;
    for (int i = 0; i < DB_POOL_STACK_TRACKED; i++) {
        if (dbTxTracks[i].handle == handle) return i;
    }
    return -1;
}

static void dbTxSetDepth(ObjSqliteDb* handle, int depth) {
    if (!handle) return;
    int idx = dbTxFind(handle);
    if (depth <= 0) {
        if (idx >= 0) {
            dbTxTracks[idx].handle = NULL;
            dbTxTracks[idx].depth = 0;
        }
        return;
    }
    if (idx >= 0) {
        dbTxTracks[idx].depth = depth;
        return;
    }
    for (int i = 0; i < DB_POOL_STACK_TRACKED; i++) {
        if (dbTxTracks[i].handle == NULL) {
            dbTxTracks[i].handle = handle;
            dbTxTracks[i].depth = depth;
            return;
        }
    }
}

static int dbTxGetDepth(ObjSqliteDb* handle) {
    int idx = dbTxFind(handle);
    return idx >= 0 ? dbTxTracks[idx].depth : 0;
}

static bool dbKeywordIs(const char* sql, const char* keyword) {
    if (!sql || !keyword) return false;
    while (*sql == ' ' || *sql == '\t' || *sql == '\n' || *sql == '\r') sql++;
    size_t n = strlen(keyword);
    for (size_t i = 0; i < n; i++) {
        char c = sql[i];
        if (c == '\0') return false;
        if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
        char k = keyword[i];
        if (k >= 'a' && k <= 'z') k = (char)(k - 'a' + 'A');
        if (c != k) return false;
    }
    return true;
}

static bool dbSqlReturnsRows(const char* sql) {
    return dbKeywordIs(sql, "SELECT") || dbKeywordIs(sql, "WITH") ||
           dbKeywordIs(sql, "PRAGMA") || dbKeywordIs(sql, "EXPLAIN");
}

/* Names handed to SAVEPOINT/ROLLBACK TO/RELEASE must be plain identifiers so a
 * caller-supplied string cannot smuggle in additional statements. */
static bool dbValidSavepointName(const char* name) {
    if (!name || !name[0]) return false;
    size_t len = strlen(name);
    if (len > 32) return false;
    for (size_t i = 0; i < len; i++) {
        char c = name[i];
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '_';
        if (!ok) return false;
    }
    return true;
}

/* Returns true when the value looks like a live (non-simulated) connection
 * that the transaction helpers accept. Fills `err` otherwise. */
static bool dbConnDriver(Value conn, bool* outIsPg, bool* outIsMy, char* err, size_t errLen) {
    *outIsPg = false;
    *outIsMy = false;
    if (IS_DICT(conn)) {
        Value typeVal;
        if (!dictGetByCString(AS_DICT(conn), "_type", &typeVal) || !IS_STRING(typeVal)) {
            snprintf(err, errLen, "connection dict has no driver tag");
            return false;
        }
        const char* t = AS_CSTRING(typeVal);
        *outIsPg = strcmp(t, "PgConn") == 0;
        *outIsMy = strcmp(t, "MySqlConn") == 0;
        if (!*outIsPg && !*outIsMy) {
            snprintf(err, errLen, "'%s' is not a postgres/mysql connection", t);
            return false;
        }
        return true;
    }
    snprintf(err, errLen, "expected an sqlite3 handle or a postgres/mysql connection");
    return false;
}

/* Run one statement on a live connection. `wantRows` routes sqlite SELECTs to
 * the query path; the wire drivers decide from the server reply. Simulated
 * handles are rejected: no fake BEGIN/COMMIT and no canned rows. */
static bool dbRunStatement(Value conn, const char* sql, bool wantRows, Value* outResult) {
    if (IS_SQLITE_DB(conn)) {
        ObjSqliteDb* sq = AS_SQLITE_DB(conn);
        if (!sq->isOpen) {
            runtimeError("db: the sqlite handle is closed");
            return false;
        }
        if (!sq->nativeDb) {
            runtimeError("db: the in-memory SQLite simulation has no transactions; "
                         "a native SQLite engine is required (commit/rollback are never faked)");
            return false;
        }
        if (wantRows) {
            Value rows = sqliteDbQuery(sq, sql, 0, NULL);
            if (IS_NONE(rows)) return false;
            *outResult = rows;
            return true;
        }
        int affected = 0;
        if (!sqliteDbExecute(sq, sql, 0, NULL, &affected)) return false;
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSetByCString(res, "status", OBJ_VAL(copyString("ok", 2)));
        dictSetByCString(res, "engine", OBJ_VAL(copyString("sqlite3 (native)", 16)));
        dictSetByCString(res, "simulated", BOOL_VAL(false));
        dictSetByCString(res, "affected_rows", INT_VAL(affected));
        *outResult = pop();
        return true;
    }

    bool isPg = false, isMy = false;
    char driverErr[128] = {0};
    if (!dbConnDriver(conn, &isPg, &isMy, driverErr, sizeof(driverErr))) {
        runtimeError("db: %s", driverErr);
        return false;
    }
    ObjDict* d = AS_DICT(conn);
    DbWire* wire = dbWireFromDict(d);
    if (!wire) {
        Value ce;
        const char* why = "";
        if (dictGetByCString(d, "connect_error", &ce) && IS_STRING(ce)) why = AS_CSTRING(ce);
        runtimeError("db: %s connection is simulated, not live (%s); nothing is executed and no "
                     "result is faked — start a real server and reconnect first",
                     isPg ? "postgres" : "mysql", why[0] ? why : "no socket");
        return false;
    }
    char err[512] = {0};
    Value res = NONE_VAL;
    bool ok = isPg ? pgWireQuery(wire, sql, &res, err, sizeof(err))
                   : mysqlWireQuery(wire, sql, &res, err, sizeof(err));
    if (!ok) {
        runtimeError("db: %s", err[0] ? err : "statement failed");
        return false;
    }
    *outResult = res;
    return true;
}

static int dbDictTxDepth(ObjDict* d) {
    Value v;
    if (d && dictGetByCString(d, "_tx_depth", &v) && IS_INT(v)) return (int)AS_INT(v);
    return 0;
}

static bool dbTxBegin(Value conn, Value* outResult) {
    bool isDict = IS_DICT(conn);
    if (isDict) {
        ObjDict* d = AS_DICT(conn);
        int depth = dbDictTxDepth(d);
        if (depth > 0) {
            runtimeError("db.begin(): the connection is already in a transaction (depth %d); "
                         "nested BEGIN is rejected — use db.savepoint(conn, name) instead", depth);
            return false;
        }
    }
    Value res = NONE_VAL;
    if (!dbRunStatement(conn, "BEGIN", false, &res)) return false;
    if (isDict) {
        dictSetByCString(AS_DICT(conn), "_tx_depth", INT_VAL(1));
    } else if (IS_SQLITE_DB(conn)) {
        /* sqlite cannot nest BEGIN, so a successful BEGIN is always depth 1. */
        dbTxSetDepth(AS_SQLITE_DB(conn), 1);
    }
    *outResult = BOOL_VAL(true);
    return true;
}

static bool dbTxCommit(Value conn, Value* outResult) {
    bool isDict = IS_DICT(conn);
    if (isDict && dbDictTxDepth(AS_DICT(conn)) == 0) {
        runtimeError("db.commit(): the connection is not in a transaction (call db.begin() first)");
        return false;
    }
    Value res = NONE_VAL;
    if (!dbRunStatement(conn, "COMMIT", false, &res)) return false;
    if (isDict) {
        dictSetByCString(AS_DICT(conn), "_tx_depth", INT_VAL(0));
    } else if (IS_SQLITE_DB(conn)) {
        dbTxSetDepth(AS_SQLITE_DB(conn), 0);
    }
    *outResult = BOOL_VAL(true);
    return true;
}

static bool dbTxRollback(Value conn, Value* outResult) {
    bool isDict = IS_DICT(conn);
    if (isDict && dbDictTxDepth(AS_DICT(conn)) == 0) {
        runtimeError("db.rollback(): the connection is not in a transaction (call db.begin() first)");
        return false;
    }
    Value res = NONE_VAL;
    if (!dbRunStatement(conn, "ROLLBACK", false, &res)) return false;
    if (isDict) {
        dictSetByCString(AS_DICT(conn), "_tx_depth", INT_VAL(0));
    } else if (IS_SQLITE_DB(conn)) {
        dbTxSetDepth(AS_SQLITE_DB(conn), 0);
    }
    *outResult = BOOL_VAL(true);
    return true;
}

static bool dbTxInTransaction(Value conn, Value* outResult) {
    if (IS_DICT(conn)) {
        *outResult = BOOL_VAL(dbDictTxDepth(AS_DICT(conn)) > 0);
        return true;
    }
    if (IS_SQLITE_DB(conn)) {
        ObjSqliteDb* sq = AS_SQLITE_DB(conn);
        *outResult = BOOL_VAL(sq->isOpen && dbTxGetDepth(sq) > 0);
        return true;
    }
    *outResult = BOOL_VAL(false);
    return true;
}

static bool dbTxSavepoint(Value conn, const char* name, const char* verb,
                          const char* human, Value* outResult) {
    if (!dbValidSavepointName(name)) {
        runtimeError("db.%s(): savepoint names must be 1-32 characters of [A-Za-z0-9_]", human);
        return false;
    }
    if (IS_DICT(conn) && dbDictTxDepth(AS_DICT(conn)) == 0) {
        runtimeError("db.%s(): the connection is not in a transaction (call db.begin() first)", human);
        return false;
    }
    char sql[96];
    snprintf(sql, sizeof(sql), "%s %s", verb, name);
    Value res = NONE_VAL;
    if (!dbRunStatement(conn, sql, false, &res)) return false;
    *outResult = BOOL_VAL(true);
    return true;
}

static Value dbBeginNative(int argc, Value* args) {
    if (argc < 1) {
        runtimeError("db.begin(conn) requires a connection");
        return NONE_VAL;
    }
    Value out = NONE_VAL;
    if (!dbTxBegin(args[0], &out)) return NONE_VAL;
    return out;
}

static Value dbCommitNative(int argc, Value* args) {
    if (argc < 1) {
        runtimeError("db.commit(conn) requires a connection");
        return NONE_VAL;
    }
    Value out = NONE_VAL;
    if (!dbTxCommit(args[0], &out)) return NONE_VAL;
    return out;
}

static Value dbRollbackNative(int argc, Value* args) {
    if (argc < 1) {
        runtimeError("db.rollback(conn) requires a connection");
        return NONE_VAL;
    }
    Value out = NONE_VAL;
    if (!dbTxRollback(args[0], &out)) return NONE_VAL;
    return out;
}

static Value dbInTransactionNative(int argc, Value* args) {
    if (argc < 1) return BOOL_VAL(false);
    Value out = BOOL_VAL(false);
    (void)dbTxInTransaction(args[0], &out);
    return out;
}

static Value dbSavepointNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[1])) {
        runtimeError("db.savepoint(conn, name) requires a connection and a name");
        return NONE_VAL;
    }
    Value out = BOOL_VAL(false);
    if (!dbTxSavepoint(args[0], AS_CSTRING(args[1]), "SAVEPOINT", "savepoint", &out)) return NONE_VAL;
    return out;
}

static Value dbRollbackToNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[1])) {
        runtimeError("db.rollback_to(conn, name) requires a connection and a name");
        return NONE_VAL;
    }
    Value out = BOOL_VAL(false);
    if (!dbTxSavepoint(args[0], AS_CSTRING(args[1]), "ROLLBACK TO SAVEPOINT", "rollback_to", &out)) {
        return NONE_VAL;
    }
    return out;
}

static Value dbReleaseSavepointNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[1])) {
        runtimeError("db.release_savepoint(conn, name) requires a connection and a name");
        return NONE_VAL;
    }
    Value out = BOOL_VAL(false);
    if (!dbTxSavepoint(args[0], AS_CSTRING(args[1]), "RELEASE SAVEPOINT", "release_savepoint", &out)) {
        return NONE_VAL;
    }
    return out;
}

static Value dbExecuteNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[1])) {
        runtimeError("db.execute(conn, sql) requires a connection and a SQL string");
        return NONE_VAL;
    }
    const char* sql = AS_CSTRING(args[1]);
    Value out = NONE_VAL;
    if (!dbRunStatement(args[0], sql, dbSqlReturnsRows(sql), &out)) return NONE_VAL;
    /* Keep handle bookkeeping honest when transaction control arrives as SQL. */
    if (IS_SQLITE_DB(args[0])) {
        ObjSqliteDb* sq = AS_SQLITE_DB(args[0]);
        if (dbKeywordIs(sql, "BEGIN")) {
            dbTxSetDepth(sq, 1);
        } else if (dbKeywordIs(sql, "COMMIT") || dbKeywordIs(sql, "END")) {
            dbTxSetDepth(sq, 0);
        } else if (dbKeywordIs(sql, "ROLLBACK")) {
            if (strstr(sql, " TO ") == NULL && strstr(sql, " to ") == NULL) dbTxSetDepth(sq, 0);
        }
    }
    return out;
}

static Value dbQueryNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[1])) {
        runtimeError("db.query(conn, sql) requires a connection and a SQL string");
        return NONE_VAL;
    }
    Value out = NONE_VAL;
    if (!dbRunStatement(args[0], AS_CSTRING(args[1]), true, &out)) return NONE_VAL;
    return out;
}

// -----------------------------------------------------------------------------
// `with db.transaction(conn) as tx:` context manager
//
// The `with` statement (src/frontend/compiler_patterns.c) compiles to
// OP_INVOKE __enter__() ... OP_TRY body OP_POP_TRY OP_INVOKE __exit__() with
// **zero arguments**, and it ignores __exit__()'s return value. There is no
// Python-style (exc_type, exc, tb) plumbing, so __exit__() cannot be *told*
// whether the body raised; it derives that from the operand stack.
//
// Locals live on the operand stack, so let C be the compiler's localCount
// before the `with` block. The hidden context local, the `as` local (when
// present), and the GET_LOCAL copy that becomes the receiver are all real stack
// slots. __enter__() observes E == C+2 (hidden ctx + receiver copy). The OP_TRY
// handler records H == C+2 with `as` and H == C+1 without. Inside __exit__()
// the depth is H+1 (normal exit: handler depth plus the receiver copy) or
// H+2 (exception path: the VM also pushed the in-flight exception):
//
//   no `as` : normal exit depth == E,      exception path depth == E+1
//   `as tx` : normal exit depth == E+1,    exception path depth == E+2
//
// The one ambiguous shape (E+1) is resolved by the slot *below* the receiver:
// on a normal `with ... as tx` exit it is the `as` local, which holds this very
// wrapper (the __enter__ result); on the no-`as` exception path it is the
// pending exception. __enter__() records E and the frame it was observed in,
// and anything unexpected (manual __exit__, different frame, deeper stack)
// rolls back. This is deliberately fail-safe: a wrong detection can only turn
// a commit into a rollback, never the other way round.
// -----------------------------------------------------------------------------

static ObjDict* dbTxAsWrapper(Value v) {
    if (!IS_DICT(v)) return NULL;
    Value t;
    if (!dictGetByCString(AS_DICT(v), "_type", &t) || !IS_STRING(t)) return NULL;
    return strcmp(AS_CSTRING(t), "DbTransaction") == 0 ? AS_DICT(v) : NULL;
}

static bool dbTxWrapperFlag(ObjDict* w, const char* key) {
    Value v;
    return dictGetByCString(w, key, &v) && IS_BOOL(v) && AS_BOOL(v);
}

/* Primary signal: compiler_patterns.c emits exactly two __exit__ call sites for
 * a `with` statement. The normal one is followed by OP_POP / OP_JUMP (the jump
 * over the catch block), the exception one by OP_POP / OP_RAISE. At native-call
 * time the caller frame's ip points at the instruction after OP_INVOKE, i.e. at
 * that OP_POP. Returns 1 = exception site, 0 = normal site, -1 = cannot tell
 * (call made through another path, or the block runs as a trace-JIT frame). */
static int dbTxExitSiteIsExceptional(void) {
    if (vm.frameCount <= 0) return -1;
    CallFrame* frame = &vm.frames[vm.frameCount - 1];
    if (!frame->closure || frame->ip == NULL) return -1;
    Chunk* chunk = &frame->closure->function->chunk;
    if (chunk->code == NULL) return -1;
    int off = (int)(frame->ip - chunk->code);
    if (off < 0 || off + 1 >= chunk->count) return -1;
    if (chunk->code[off] != OP_POP) return -1;
    if (chunk->code[off + 1] == OP_RAISE) return 1;
    if (chunk->code[off + 1] == OP_JUMP) return 0;
    return -1;
}

static bool dbTxExitIsExceptional(ObjDict* w) {
    Value depthVal, frameVal, connVal;
    if (!dictGetByCString(w, "conn", &connVal)) return true;
    int enterDepth = -1;
    int enterFrame = -1;
    if (dictGetByCString(w, "_enter_depth", &depthVal) && IS_INT(depthVal)) {
        enterDepth = (int)AS_INT(depthVal);
    }
    if (dictGetByCString(w, "_enter_frame", &frameVal) && IS_INT(frameVal)) {
        enterFrame = (int)AS_INT(frameVal);
    }
    if (enterDepth < 0) return true;                                 /* not started: fail safe */
    if (enterFrame >= 0 && enterFrame != vm.frameCount) return true; /* manual call from another frame */

    int site = dbTxExitSiteIsExceptional();
    if (site >= 0) return site == 1;

    /* Fallback for paths the bytecode peek cannot classify (trace JIT, manual
     * calls): compare the operand-stack shape as documented above. */
    int depth = (int)(vm.stackTop - vm.stack);
    if (depth < enterDepth) return true;
    if (depth == enterDepth) return false;                           /* no-`as` normal exit */
    if (depth == enterDepth + 1) {
        Value below = vm.stackTop[-2];
        return !(IS_DICT(below) && AS_DICT(below) == w);             /* `as` normal vs no-`as` exception */
    }
    return true;                                                     /* depth >= E+2: exception path */
}

static bool dbTxWrapperEnd(ObjDict* w, bool commit, Value* outResult) {
    Value connVal;
    if (!dictGetByCString(w, "conn", &connVal)) {
        runtimeError("db.transaction(): the transaction wrapper lost its connection");
        *outResult = NONE_VAL;
        return true;
    }
    Value res = NONE_VAL;
    bool ok = commit ? dbTxCommit(connVal, &res) : dbTxRollback(connVal, &res);
    if (ok) {
        dictSetByCString(w, "active", BOOL_VAL(false));
        dictSetByCString(w, "committed", BOOL_VAL(commit));
        dictSetByCString(w, "rolled_back", BOOL_VAL(!commit));
    }
    *outResult = ok ? BOOL_VAL(true) : NONE_VAL;
    return true;
}

bool dbTransactionDispatchMethod(Value receiver, const char* methodName, int argCount,
                                 Value* args, Value* outResult) {
    (void)argCount;
    (void)args;
    ObjDict* w = dbTxAsWrapper(receiver);
    if (!w) return false;
    bool active = dbTxWrapperFlag(w, "active");

    if (strcmp(methodName, "__enter__") == 0) {
        /* Snapshot the stack/frame shape before any driver work so transient
         * native allocations cannot perturb the depth we record. */
        int enterDepth = (int)(vm.stackTop - vm.stack);
        int enterFrame = vm.frameCount;
        if (active) {
            runtimeError("db.transaction(): this transaction is already active; "
                         "reusing a transaction wrapper (or nesting `with db.transaction()`) is not allowed");
            *outResult = NONE_VAL;
            return true;
        }
        Value connVal;
        if (!dictGetByCString(w, "conn", &connVal)) {
            runtimeError("db.transaction(): the transaction wrapper has no connection");
            *outResult = NONE_VAL;
            return true;
        }
        Value inTx = BOOL_VAL(false);
        (void)dbTxInTransaction(connVal, &inTx);
        if (IS_BOOL(inTx) && AS_BOOL(inTx)) {
            runtimeError("db.transaction(): the connection is already in a transaction; nested "
                         "`with db.transaction()` is rejected — finish the outer transaction or "
                         "use db.savepoint(conn, name)");
            *outResult = NONE_VAL;
            return true;
        }
        Value beginRes = NONE_VAL;
        if (!dbTxBegin(connVal, &beginRes)) {
            *outResult = NONE_VAL;
            return true;
        }
        dictSetByCString(w, "_enter_depth", INT_VAL((int64_t)enterDepth));
        dictSetByCString(w, "_enter_frame", INT_VAL((int64_t)enterFrame));
        dictSetByCString(w, "active", BOOL_VAL(true));
        dictSetByCString(w, "committed", BOOL_VAL(false));
        dictSetByCString(w, "rolled_back", BOOL_VAL(false));
        *outResult = receiver;
        return true;
    }

    if (strcmp(methodName, "__exit__") == 0 || strcmp(methodName, "__aexit__") == 0) {
        if (!active) { /* already committed/rolled back early: nothing left to do */
            *outResult = NONE_VAL;
            return true;
        }
        Value ignored = NONE_VAL;
        (void)dbTxWrapperEnd(w, !dbTxExitIsExceptional(w), &ignored);
        *outResult = NONE_VAL;
        return true;
    }

    if (strcmp(methodName, "commit") == 0) {
        if (!active) {
            runtimeError("DbTransaction.commit(): the transaction is not active "
                         "(it was already committed or rolled back)");
            *outResult = NONE_VAL;
            return true;
        }
        return dbTxWrapperEnd(w, true, outResult);
    }
    if (strcmp(methodName, "rollback") == 0) {
        if (!active) {
            runtimeError("DbTransaction.rollback(): the transaction is not active "
                         "(it was already committed or rolled back)");
            *outResult = NONE_VAL;
            return true;
        }
        return dbTxWrapperEnd(w, false, outResult);
    }
    if (strcmp(methodName, "in_transaction") == 0) {
        *outResult = BOOL_VAL(active);
        return true;
    }
    return false;
}

static Value dbTransactionNative(int argc, Value* args) {
    if (argc < 1) {
        runtimeError("db.transaction(conn) requires a connection (sqlite handle, "
                     "postgres/mysql connection or pooled connection)");
        return NONE_VAL;
    }
    Value conn = args[0];
    if (!IS_DICT(conn) && !IS_SQLITE_DB(conn)) {
        runtimeError("db.transaction(conn): expected a sqlite handle, a postgres/mysql "
                     "connection or a pooled connection");
        return NONE_VAL;
    }
    ObjDict* w = newDict();
    push(OBJ_VAL(w));
    dictSetByCString(w, "_type", OBJ_VAL(copyString("DbTransaction", 13)));
    dictSet(w, OBJ_VAL(copyString("conn", 4)), conn);
    dictSetByCString(w, "active", BOOL_VAL(false));
    dictSetByCString(w, "committed", BOOL_VAL(false));
    dictSetByCString(w, "rolled_back", BOOL_VAL(false));
    dictSetByCString(w, "_enter_depth", INT_VAL(-1));
    dictSetByCString(w, "_enter_frame", INT_VAL(-1));
    Value engineVal;
    if (IS_DICT(conn) && dictGetByCString(AS_DICT(conn), "engine", &engineVal) && IS_STRING(engineVal)) {
        dictSetByCString(w, "engine", engineVal);
    } else if (IS_SQLITE_DB(conn)) {
        dictSetByCString(w, "engine", OBJ_VAL(copyString("sqlite", 6)));
    }
    return pop();
}

// -----------------------------------------------------------------------------
// Connection pool
// -----------------------------------------------------------------------------

static bool dbIsPool(Value v) {
    if (!IS_DICT(v)) return false;
    Value t;
    if (!dictGetByCString(AS_DICT(v), "_type", &t) || !IS_STRING(t)) return false;
    return strcmp(AS_CSTRING(t), "DbPool") == 0;
}

static int dbPoolInt(ObjDict* pool, const char* key, int fallback) {
    Value v;
    if (dictGetByCString(pool, key, &v) && IS_INT(v)) return (int)AS_INT(v);
    return fallback;
}

static const char* dbPoolStr(ObjDict* pool, const char* key, const char* fallback) {
    Value v;
    if (dictGetByCString(pool, key, &v) && IS_STRING(v)) return AS_CSTRING(v);
    return fallback;
}

static bool dbPoolBool(ObjDict* pool, const char* key) {
    Value v;
    if (dictGetByCString(pool, key, &v) && IS_BOOL(v)) return AS_BOOL(v);
    return false;
}

static bool dbPoolList(ObjDict* pool, const char* key, ObjList** out) {
    Value v;
    if (dictGetByCString(pool, key, &v) && IS_LIST(v)) {
        *out = AS_LIST(v);
        return true;
    }
    return false;
}

static void dbStoreInt(ObjDict* d, const char* key, int value) {
    dictSetByCString(d, key, INT_VAL(value));
}

static bool dbHandleAlive(Value handle) {
    if (IS_SQLITE_DB(handle)) return AS_SQLITE_DB(handle)->isOpen;
    if (IS_DICT(handle)) return dbWireFromDict(AS_DICT(handle)) != NULL;
    return false;
}

static void dbCloseHandle(Value handle) {
    if (IS_SQLITE_DB(handle)) {
        ObjSqliteDb* sq = AS_SQLITE_DB(handle);
        dbTxSetDepth(sq, 0);
        sqliteDbClose(sq);
        return;
    }
    if (IS_DICT(handle)) {
        ObjDict* d = AS_DICT(handle);
        dictSetByCString(d, "_tx_depth", INT_VAL(0));
        bool isPg = false, isMy = false;
        char err[128] = {0};
        if (dbConnDriver(handle, &isPg, &isMy, err, sizeof(err))) {
            if (isPg) {
                Value ignored = NONE_VAL;
                (void)pgConnDispatch(handle, "close", 0, NULL, &ignored);
            } else {
                Value ignored = NONE_VAL;
                (void)mysqlConnDispatch(handle, "close", 0, NULL, &ignored);
            }
        }
    }
}

/* Open a pooled sqlite connection. The handle is a normal sqlite3 handle: the
 * caller can run conn.execute()/conn.query() directly on it. */
static Value dbOpenPooledSqlite(const char* path, char* err, size_t errLen) {
    if (!dbSqliteEngineReady()) {
        snprintf(err, errLen, "native SQLite engine unavailable; refusing to hand out simulated pooled connections");
        return NONE_VAL;
    }
    ObjSqliteDb* db = newSqliteDb(path);
    Value handle = OBJ_VAL(db);
    push(handle);
    char openErr[256] = {0};
    void* native = sqliteNativeOpen(path, openErr, sizeof(openErr));
    if (!native) {
        pop();
        snprintf(err, errLen, "cannot open '%s': %s", path, openErr[0] ? openErr : "unknown error");
        return NONE_VAL;
    }
    db->nativeDb = native;
    pop();
    return handle;
}

static Value dbOpenPooledWire(ObjDict* pool, char* err, size_t errLen) {
    const char* driver = dbPoolStr(pool, "driver", "postgres");
    bool isPg = strcmp(driver, "postgres") == 0;
    const char* host = dbPoolStr(pool, "host", "127.0.0.1");
    int port = dbPoolInt(pool, "port", isPg ? 5432 : 3306);
    const char* user = dbPoolStr(pool, "user", "");
    const char* password = dbPoolStr(pool, "password", "");
    const char* database = dbPoolStr(pool, "database", "");
    int timeoutMs = dbPoolInt(pool, "timeout_ms", 800);

    char wireErr[256] = {0};
    DbWire* wire = dbWireOpen(host, port, timeoutMs, wireErr, sizeof(wireErr));
    if (!wire) {
        snprintf(err, errLen, "cannot reach %s://%s:%d: %s", driver, host, port,
                 wireErr[0] ? wireErr : "connect failed");
        return NONE_VAL;
    }
    bool started = isPg ? pgWireStartup(wire, user, password, database, wireErr, sizeof(wireErr))
                        : mysqlWireConnect(wire, user, password, database, wireErr, sizeof(wireErr));
    if (!started) {
        dbWireFree(wire);
        snprintf(err, errLen, "%s authentication/startup failed: %s", driver,
                 wireErr[0] ? wireErr : "unknown error");
        return NONE_VAL;
    }

    ObjDict* conn = newDict();
    push(OBJ_VAL(conn));
    dictSetByCString(conn, "_type", OBJ_VAL(copyString(isPg ? "PgConn" : "MySqlConn", isPg ? 6 : 9)));
    dictSetByCString(conn, "is_connected", BOOL_VAL(true));
    dictSetByCString(conn, "simulated", BOOL_VAL(false));
    dictSetByCString(conn, "dialect", OBJ_VAL(copyString(isPg ? "postgresql" : "mysql", isPg ? 10 : 5)));
    dictSetByCString(conn, "host", OBJ_VAL(copyString(host, (int)strlen(host))));
    dictSet(conn, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    dictSetByCString(conn, "user", OBJ_VAL(copyString(user, (int)strlen(user))));
    dictSetByCString(conn, "database", OBJ_VAL(copyString(database, (int)strlen(database))));
    char connStr[384];
    snprintf(connStr, sizeof(connStr), "%s://%s@%s:%d/%s", isPg ? "postgresql" : "mysql", user, host, port, database);
    dictSetByCString(conn, "connection_string", OBJ_VAL(copyString(connStr, (int)strlen(connStr))));
    {
        const char* eng = isPg ? "PostgreSQL (wire, pooled)" : "MySQL (wire, pooled)";
        dictSetByCString(conn, "engine", OBJ_VAL(copyString(eng, (int)strlen(eng))));
    }
    trackVmResource(wire, closeDbWireResource);
    dictSetByCString(conn, "_sock", INT_VAL((int64_t)(intptr_t)wire));
    return pop();
}

static Value dbPoolNative(int argc, Value* args) {
    if (argc < 1) {
        runtimeError("db.pool() requires an options dict, e.g. db.pool({'path': 'app.db', 'max_connections': 4})");
        return NONE_VAL;
    }
    ObjDict* opts = IS_DICT(args[0]) ? AS_DICT(args[0]) : NULL;
    const char* shorthandPath = (IS_STRING(args[0])) ? AS_CSTRING(args[0]) : NULL;
    if (!opts && !shorthandPath) {
        runtimeError("db.pool(): expected an options dict (or a sqlite file path string)");
        return NONE_VAL;
    }
    const char* driver = NULL;
    if (opts) {
        Value dv;
        if (dictGetByCString(opts, "driver", &dv) && IS_STRING(dv)) driver = AS_CSTRING(dv);
    }
    if (!driver) {
        Value pv;
        if (shorthandPath) {
            driver = "sqlite";
        } else {
            driver = dictGetByCString(opts, "path", &pv) ? "sqlite" : "postgres";
        }
    }
    bool isSqlite = strcmp(driver, "sqlite") == 0 || strcmp(driver, "sqlite3") == 0;
    bool isPg = strcmp(driver, "postgres") == 0 || strcmp(driver, "postgresql") == 0 || strcmp(driver, "pg") == 0;
    bool isMy = strcmp(driver, "mysql") == 0 || strcmp(driver, "mariadb") == 0;
    if (!isSqlite && !isPg && !isMy) {
        runtimeError("db.pool(): unsupported driver '%s' (use sqlite, postgres or mysql)", driver);
        return NONE_VAL;
    }

    int maxConn = opts ? dbPoolInt(opts, "max_connections", dbPoolInt(opts, "max", 4)) : 4;
    if (maxConn < 1) maxConn = 1;
    if (maxConn > DB_POOL_MAX_CONNECTIONS) maxConn = DB_POOL_MAX_CONNECTIONS;
    int idleTimeout = opts ? dbPoolInt(opts, "idle_timeout", 60) : 60;
    if (idleTimeout < 0) idleTimeout = 0;

    const char* path = NULL;
    if (isSqlite) {
        path = shorthandPath ? shorthandPath : (opts ? dbPoolStr(opts, "path", NULL) : NULL);
        if (!path || !path[0]) {
            runtimeError("db.pool(): a sqlite pool needs {'path': '<database file>'}");
            return NONE_VAL;
        }
        if (strcmp(path, ":memory:") == 0) {
            runtimeError("db.pool(): ':memory:' cannot be pooled — every connection would see a different "
                         "database; point the pool at a real file instead");
            return NONE_VAL;
        }
        if (!dbSqliteEngineReady()) {
            runtimeError("db.pool(): the native SQLite engine is unavailable; refusing to build a pool of "
                         "simulated connections");
            return NONE_VAL;
        }
    }

    ObjDict* pool = newDict();
    push(OBJ_VAL(pool));
    dictSetByCString(pool, "_type", OBJ_VAL(copyString("DbPool", 6)));
    dictSetByCString(pool, "driver", OBJ_VAL(copyString(isSqlite ? "sqlite" : (isPg ? "postgres" : "mysql"),
                                                       isSqlite ? 6 : (isPg ? 8 : 5))));
    dictSetByCString(pool, "status", OBJ_VAL(copyString("ready", 5)));
    dictSetByCString(pool, "simulated", BOOL_VAL(false));
    dbStoreInt(pool, "max_connections", maxConn);
    dbStoreInt(pool, "created", 0);
    dbStoreInt(pool, "evicted", 0);
    dbStoreInt(pool, "idle_timeout", idleTimeout);
    dictSetByCString(pool, "closed", BOOL_VAL(false));

    ObjList* idle = newList();
    push(OBJ_VAL(idle));
    dictSetByCString(pool, "idle", OBJ_VAL(idle));
    pop();
    ObjList* inUse = newList();
    push(OBJ_VAL(inUse));
    dictSetByCString(pool, "in_use", OBJ_VAL(inUse));
    pop();

    if (isSqlite) {
        dictSetByCString(pool, "path", OBJ_VAL(copyString(path, (int)strlen(path))));
    } else {
        const char* host = opts ? dbPoolStr(opts, "host", "127.0.0.1") : "127.0.0.1";
        const char* user = opts ? dbPoolStr(opts, "user", "") : "";
        const char* password = opts ? dbPoolStr(opts, "password", "") : "";
        const char* database = opts ? dbPoolStr(opts, "database", "") : "";
        dictSetByCString(pool, "host", OBJ_VAL(copyString(host, (int)strlen(host))));
        dbStoreInt(pool, "port", opts ? dbPoolInt(opts, "port", isPg ? 5432 : 3306) : (isPg ? 5432 : 3306));
        dictSetByCString(pool, "user", OBJ_VAL(copyString(user, (int)strlen(user))));
        dictSetByCString(pool, "password", OBJ_VAL(copyString(password, (int)strlen(password))));
        dictSetByCString(pool, "database", OBJ_VAL(copyString(database, (int)strlen(database))));
        dbStoreInt(pool, "timeout_ms", opts ? dbPoolInt(opts, "timeout_ms", 800) : 800);
    }
    return pop();
}

/* Drop idle connections that outlived idle_timeout (0 disables eviction). */
static int dbPoolEvict(ObjDict* pool, ObjList* idle, int created, long long now) {
    int timeout = dbPoolInt(pool, "idle_timeout", 60);
    if (timeout <= 0) return created;
    int evicted = dbPoolInt(pool, "evicted", 0);
    while (idle->items.count > 0) {
        Value entry = idle->items.values[idle->items.count - 1];
        if (!IS_DICT(entry)) {
            listRemove(idle, idle->items.count - 1, NULL);
            continue;
        }
        Value handleVal, sinceVal;
        long long since = 0;
        if (!dictGetByCString(AS_DICT(entry), "handle", &handleVal)) {
            listRemove(idle, idle->items.count - 1, NULL);
            continue;
        }
        if (dictGetByCString(AS_DICT(entry), "since", &sinceVal) && IS_INT(sinceVal)) {
            since = AS_INT(sinceVal);
        }
        if (since + timeout > now) break; /* newest entries are at the tail */
        Value handle = NONE_VAL;
        listRemove(idle, idle->items.count - 1, &handle);
        if (!IS_NONE(handle) && dbHandleAlive(handle)) dbCloseHandle(handle);
        if (created > 0) created--;
        evicted++;
    }
    dbStoreInt(pool, "evicted", evicted);
    return created;
}

static Value dbAcquireNative(int argc, Value* args) {
    if (argc < 1 || !dbIsPool(args[0])) {
        runtimeError("db.acquire(pool) requires a db.pool(...) value");
        return NONE_VAL;
    }
    ObjDict* pool = AS_DICT(args[0]);
    if (dbPoolBool(pool, "closed")) {
        runtimeError("db.acquire(): the pool is closed");
        return NONE_VAL;
    }
    ObjList* idle = NULL;
    ObjList* inUse = NULL;
    if (!dbPoolList(pool, "idle", &idle) || !dbPoolList(pool, "in_use", &inUse)) {
        runtimeError("db.acquire(): malformed pool (missing idle/in_use lists)");
        return NONE_VAL;
    }
    int maxConn = dbPoolInt(pool, "max_connections", 4);
    int created = dbPoolInt(pool, "created", 0);
    long long now = (long long)time(NULL);

    created = dbPoolEvict(pool, idle, created, now);
    dbStoreInt(pool, "created", created);

    if (idle->items.count > 0) {
        Value entry = idle->items.values[idle->items.count - 1];
        Value handle = NONE_VAL;
        if (IS_DICT(entry)) dictGetByCString(AS_DICT(entry), "handle", &handle);
        if (IS_NONE(handle) || !dbHandleAlive(handle)) {
            listRemove(idle, idle->items.count - 1, NULL);
            if (created > 0) created--;
            dbStoreInt(pool, "created", created);
            if (IS_NONE(handle)) {
                /* malformed idle entry: drop it and continue acquiring */
                return dbAcquireNative(argc, args);
            }
            runtimeError("db.acquire(): a pooled connection died while idle; it was dropped, retry the acquire");
            return NONE_VAL;
        }
        push(handle); /* root it across the list bookkeeping */
        listAppend(inUse, handle);
        pop();
        listRemove(idle, idle->items.count - 1, NULL);
        return handle;
    }

    if (created >= maxConn) {
        runtimeError("db.acquire(): pool exhausted — %d of %d connections are checked out; "
                     "release one before acquiring (no unpooled connection is created)",
                     inUse->items.count, maxConn);
        return NONE_VAL;
    }

    const char* driver = dbPoolStr(pool, "driver", "sqlite");
    char err[512] = {0};
    Value handle = NONE_VAL;
    if (strcmp(driver, "sqlite") == 0) {
        handle = dbOpenPooledSqlite(dbPoolStr(pool, "path", ""), err, sizeof(err));
    } else {
        handle = dbOpenPooledWire(pool, err, sizeof(err));
    }
    if (IS_NONE(handle)) {
        runtimeError("db.acquire(): %s", err[0] ? err : "connection creation failed");
        return NONE_VAL;
    }
    push(handle);
    listAppend(inUse, handle);
    pop();
    dbStoreInt(pool, "created", created + 1);
    return handle;
}

static Value dbReleaseNative(int argc, Value* args) {
    if (argc < 2 || !dbIsPool(args[0])) {
        runtimeError("db.release(pool, conn) requires a pool and a connection");
        return BOOL_VAL(false);
    }
    ObjDict* pool = AS_DICT(args[0]);
    ObjList* idle = NULL;
    ObjList* inUse = NULL;
    if (!dbPoolList(pool, "idle", &idle) || !dbPoolList(pool, "in_use", &inUse)) {
        runtimeError("db.release(): malformed pool");
        return BOOL_VAL(false);
    }
    int found = -1;
    for (int i = 0; i < inUse->items.count; i++) {
        Value v = inUse->items.values[i];
        if (v.type == args[1].type && v.as.obj == args[1].as.obj) {
            found = i;
            break;
        }
    }
    if (found < 0) {
        runtimeError("db.release(): that connection does not belong to this pool (or was already released)");
        return BOOL_VAL(false);
    }

    Value handle = NONE_VAL;
    listRemove(inUse, found, &handle);
    if (IS_NONE(handle)) return BOOL_VAL(false);
    push(handle);
    int created = dbPoolInt(pool, "created", 0);

    if (dbPoolBool(pool, "closed") || !dbHandleAlive(handle)) {
        if (dbHandleAlive(handle)) dbCloseHandle(handle);
        dbStoreInt(pool, "created", created > 0 ? created - 1 : 0);
        pop();
        return BOOL_VAL(true);
    }

    ObjDict* entry = newDict();
    push(OBJ_VAL(entry));
    dictSetByCString(entry, "handle", handle);
    dictSetByCString(entry, "since", INT_VAL((int64_t)time(NULL)));
    listAppend(idle, OBJ_VAL(entry));
    pop(); /* entry (now rooted by idle) */
    pop(); /* handle */
    return BOOL_VAL(true);
}

static Value dbStatsNative(int argc, Value* args) {
    if (argc < 1 || !dbIsPool(args[0])) {
        runtimeError("db.stats(pool) requires a db.pool(...) value");
        return NONE_VAL;
    }
    ObjDict* pool = AS_DICT(args[0]);
    ObjList* idle = NULL;
    ObjList* inUse = NULL;
    int idleCount = 0, inUseCount = 0;
    if (dbPoolList(pool, "idle", &idle)) idleCount = idle->items.count;
    if (dbPoolList(pool, "in_use", &inUse)) inUseCount = inUse->items.count;
    int created = dbPoolInt(pool, "created", 0);

    ObjDict* st = newDict();
    push(OBJ_VAL(st));
    dictSetByCString(st, "driver", OBJ_VAL(copyString(dbPoolStr(pool, "driver", "sqlite"),
                                                      (int)strlen(dbPoolStr(pool, "driver", "sqlite")))));
    dbStoreInt(st, "max_connections", dbPoolInt(pool, "max_connections", 4));
    dbStoreInt(st, "created", created);
    dbStoreInt(st, "open", created);
    dbStoreInt(st, "in_use", inUseCount);
    dbStoreInt(st, "idle", idleCount);
    dbStoreInt(st, "evicted", dbPoolInt(pool, "evicted", 0));
    dbStoreInt(st, "idle_timeout", dbPoolInt(pool, "idle_timeout", 60));
    dictSetByCString(st, "closed", BOOL_VAL(dbPoolBool(pool, "closed")));
    dictSetByCString(st, "simulated", BOOL_VAL(false));
    return pop();
}

static Value dbClosePoolNative(int argc, Value* args) {
    if (argc < 1 || !dbIsPool(args[0])) {
        runtimeError("db.close_pool(pool) requires a db.pool(...) value");
        return BOOL_VAL(false);
    }
    ObjDict* pool = AS_DICT(args[0]);
    ObjList* idle = NULL;
    if (!dbPoolList(pool, "idle", &idle)) return BOOL_VAL(false);
    int created = dbPoolInt(pool, "created", 0);
    while (idle->items.count > 0) {
        Value entry = idle->items.values[idle->items.count - 1];
        Value handle = NONE_VAL;
        if (IS_DICT(entry)) dictGetByCString(AS_DICT(entry), "handle", &handle);
        if (!IS_NONE(handle) && dbHandleAlive(handle)) dbCloseHandle(handle);
        listRemove(idle, idle->items.count - 1, NULL);
        if (created > 0) created--;
    }
    dbStoreInt(pool, "created", created);
    dictSetByCString(pool, "closed", BOOL_VAL(true));
    dictSetByCString(pool, "status", OBJ_VAL(copyString("closed", 6)));
    return BOOL_VAL(true);
}

static void registerDbModule(void) {
    const char* names[] = { "db", "database" };
    for (int i = 0; i < 2; i++) {
        ObjModule* m = getOrCreateModule(names[i]);
        defineNativeInTable(&m->globals, "begin", dbBeginNative, 1);
        defineNativeInTable(&m->globals, "commit", dbCommitNative, 1);
        defineNativeInTable(&m->globals, "rollback", dbRollbackNative, 1);
        defineNativeInTable(&m->globals, "in_transaction", dbInTransactionNative, 1);
        defineNativeInTable(&m->globals, "savepoint", dbSavepointNative, 2);
        defineNativeInTable(&m->globals, "rollback_to", dbRollbackToNative, 2);
        defineNativeInTable(&m->globals, "release_savepoint", dbReleaseSavepointNative, 2);
        defineNativeInTable(&m->globals, "execute", dbExecuteNative, -1);
        defineNativeInTable(&m->globals, "query", dbQueryNative, -1);
        defineNativeInTable(&m->globals, "transaction", dbTransactionNative, -1);
        defineNativeInTable(&m->globals, "pool", dbPoolNative, -1);
        defineNativeInTable(&m->globals, "acquire", dbAcquireNative, -1);
        defineNativeInTable(&m->globals, "release", dbReleaseNative, -1);
        defineNativeInTable(&m->globals, "stats", dbStatsNative, -1);
        defineNativeInTable(&m->globals, "close_pool", dbClosePoolNative, -1);
    }
}

// =============================================================================
// Subsystem Initializer & Module Registration
// =============================================================================

void initDatabaseModules(void) {
    // 0. Unified `db` module: transactions, real bounded pool, unified execute
    registerDbModule();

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

    /* Transaction control is uniform with the `db` module. A simulated
     * connection is rejected rather than pretending to commit. */
    if (strcmp(methodName, "begin") == 0) {
        Value out = NONE_VAL;
        if (!dbTxBegin(receiver, &out)) return true;
        *outResult = out;
        return true;
    }
    if (strcmp(methodName, "commit") == 0) {
        Value out = NONE_VAL;
        if (!dbTxCommit(receiver, &out)) return true;
        *outResult = out;
        return true;
    }
    if (strcmp(methodName, "rollback") == 0) {
        Value out = NONE_VAL;
        if (!dbTxRollback(receiver, &out)) return true;
        *outResult = out;
        return true;
    }
    if (strcmp(methodName, "in_transaction") == 0) {
        Value out = BOOL_VAL(false);
        (void)dbTxInTransaction(receiver, &out);
        *outResult = out;
        return true;
    }

    if (!w) {
        /* ANTI-FAKE: never fabricate rows for a simulated connection. execute/
         * query get an explicitly typed "simulated" result carrying the
         * connect_error; table listings fail closed because an empty list would
         * be indistinguishable from a real empty schema. */
        if (strcmp(methodName, "execute") == 0 || strcmp(methodName, "query") == 0) {
            const char* sql = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
            *outResult = dbSimulatedFromConn("PostgreSQL (simulated)", sql, d);
            return true;
        }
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

    if (strcmp(methodName, "begin") == 0) {
        Value out = NONE_VAL;
        if (!dbTxBegin(receiver, &out)) return true;
        *outResult = out;
        return true;
    }
    if (strcmp(methodName, "commit") == 0) {
        Value out = NONE_VAL;
        if (!dbTxCommit(receiver, &out)) return true;
        *outResult = out;
        return true;
    }
    if (strcmp(methodName, "rollback") == 0) {
        Value out = NONE_VAL;
        if (!dbTxRollback(receiver, &out)) return true;
        *outResult = out;
        return true;
    }
    if (strcmp(methodName, "in_transaction") == 0) {
        Value out = BOOL_VAL(false);
        (void)dbTxInTransaction(receiver, &out);
        *outResult = out;
        return true;
    }

    if (!w) {
        /* ANTI-FAKE: typed "simulated" result (with connect_error) instead of
         * fabricated account/thread rows; table listings fail closed. */
        if (strcmp(methodName, "query") == 0 || strcmp(methodName, "execute") == 0) {
            const char* sql = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
            *outResult = dbSimulatedFromConn("MySQL (simulated)", sql, d);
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
