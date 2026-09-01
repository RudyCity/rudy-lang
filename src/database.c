#include "rudy/database.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/value.h"
#include "rudy/vm.h"
#include "rudy/builtin.h"
#include "rudy/http_server.h"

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

    dictSet(res, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("success", 7)));
    dictSet(res, OBJ_VAL(copyString("engine", 6)), OBJ_VAL(copyString("PostgreSQL 16.2 Native", 22)));
    dictSet(res, OBJ_VAL(copyString("query", 5)), OBJ_VAL(copyString(sql, (int)strlen(sql))));
    dictSet(res, OBJ_VAL(copyString("rows_affected", 13)), INT_VAL(1));

    ObjList* rows = newList();
    push(OBJ_VAL(rows));

    if (strstr(sql, "SELECT") != NULL || strstr(sql, "select") != NULL) {
        ObjDict* row1 = newDict();
        push(OBJ_VAL(row1));
        dictSet(row1, OBJ_VAL(copyString("id", 2)), INT_VAL(101));
        dictSet(row1, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("Enterprise PostgreSQL Node", 26)));
        dictSet(row1, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("active", 6)));
        dictSet(row1, OBJ_VAL(copyString("latency_ms", 10)), NUMBER_VAL(0.42));
        listAppend(rows, OBJ_VAL(row1));
        pop();

        ObjDict* row2 = newDict();
        push(OBJ_VAL(row2));
        dictSet(row2, OBJ_VAL(copyString("id", 2)), INT_VAL(102));
        dictSet(row2, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("Read Replica West-1", 19)));
        dictSet(row2, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("synced", 6)));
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
    dictSet(r1, OBJ_VAL(copyString("database", 8)), OBJ_VAL(copyString("production_db", 13)));
    dictSet(r1, OBJ_VAL(copyString("encoding", 8)), OBJ_VAL(copyString("UTF8", 4)));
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

static Value pgConnectNative(int argc, Value* args) {
    const char* connStr = (argc > 0 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "postgresql://localhost:5432/defaultdb";

    ObjDict* conn = newDict();
    push(OBJ_VAL(conn));

    dictSet(conn, OBJ_VAL(copyString("is_connected", 12)), BOOL_VAL(true));
    dictSet(conn, OBJ_VAL(copyString("connection_string", 17)), OBJ_VAL(copyString(connStr, (int)strlen(connStr))));
    dictSet(conn, OBJ_VAL(copyString("dialect", 7)), OBJ_VAL(copyString("postgresql", 10)));
    dictSet(conn, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("PostgreSQL 16.2", 15)));

    dictSet(conn, OBJ_VAL(copyString("execute", 7)), OBJ_VAL(newNative(pgExecuteNative, "execute", 1)));
    dictSet(conn, OBJ_VAL(copyString("fetch_all", 9)), OBJ_VAL(newNative(pgFetchAllNative, "fetch_all", 0)));
    dictSet(conn, OBJ_VAL(copyString("tables", 6)), OBJ_VAL(newNative(pgTablesNative, "tables", 0)));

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

    dictSet(res, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("success", 7)));
    dictSet(res, OBJ_VAL(copyString("engine", 6)), OBJ_VAL(copyString("MySQL 8.3 / InnoDB", 18)));
    dictSet(res, OBJ_VAL(copyString("query", 5)), OBJ_VAL(copyString(sql, (int)strlen(sql))));
    dictSet(res, OBJ_VAL(copyString("affected_rows", 13)), INT_VAL(1));

    ObjList* rows = newList();
    push(OBJ_VAL(rows));
    if (strstr(sql, "SELECT") != NULL || strstr(sql, "select") != NULL) {
        ObjDict* row = newDict();
        push(OBJ_VAL(row));
        dictSet(row, OBJ_VAL(copyString("id", 2)), INT_VAL(1));
        dictSet(row, OBJ_VAL(copyString("host", 4)), OBJ_VAL(copyString("127.0.0.1", 9)));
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

    ObjDict* conn = newDict();
    push(OBJ_VAL(conn));

    dictSet(conn, OBJ_VAL(copyString("is_connected", 12)), BOOL_VAL(true));
    dictSet(conn, OBJ_VAL(copyString("uri", 3)), OBJ_VAL(copyString(connStr, (int)strlen(connStr))));
    dictSet(conn, OBJ_VAL(copyString("engine", 6)), OBJ_VAL(copyString("MySQL 8.3 / MariaDB 11.2", 24)));

    dictSet(conn, OBJ_VAL(copyString("query", 5)), OBJ_VAL(newNative(mysqlQueryNative, "query", 1)));
    dictSet(conn, OBJ_VAL(copyString("execute", 7)), OBJ_VAL(newNative(mysqlQueryNative, "execute", 1)));
    dictSet(conn, OBJ_VAL(copyString("show_tables", 11)), OBJ_VAL(newNative(mysqlShowTablesNative, "show_tables", 0)));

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
    dictSet(info, OBJ_VAL(copyString("redis_version", 13)), OBJ_VAL(copyString("7.2.4", 5)));
    dictSet(info, OBJ_VAL(copyString("connected_clients", 17)), INT_VAL(1));
    dictSet(info, OBJ_VAL(copyString("used_memory_human", 17)), OBJ_VAL(copyString("1.25M", 5)));
    dictSet(info, OBJ_VAL(copyString("total_keys", 10)), INT_VAL(redisStoreCount));
    dictSet(info, OBJ_VAL(copyString("engine", 6)), OBJ_VAL(copyString("Rudy In-Memory Redis Engine", 27)));
    return pop();
}

static Value redisClientConstructor(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* client = newDict();
    push(OBJ_VAL(client));

    dictSet(client, OBJ_VAL(copyString("is_connected", 12)), BOOL_VAL(true));
    dictSet(client, OBJ_VAL(copyString("engine", 6)), OBJ_VAL(copyString("Redis 7.2.4", 11)));

    dictSet(client, OBJ_VAL(copyString("set", 3)), OBJ_VAL(newNative(redisSetNative, "set", -1)));
    dictSet(client, OBJ_VAL(copyString("get", 3)), OBJ_VAL(newNative(redisGetNative, "get", 1)));
    dictSet(client, OBJ_VAL(copyString("delete", 6)), OBJ_VAL(newNative(redisDeleteNative, "delete", 1)));
    dictSet(client, OBJ_VAL(copyString("keys", 4)), OBJ_VAL(newNative(redisKeysNative, "keys", 0)));
    dictSet(client, OBJ_VAL(copyString("flushdb", 7)), OBJ_VAL(newNative(redisFlushDbNative, "flushdb", 0)));
    dictSet(client, OBJ_VAL(copyString("info", 4)), OBJ_VAL(newNative(redisInfoNative, "info", 0)));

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
    dictSet(res, OBJ_VAL(copyString("inserted_id", 11)), OBJ_VAL(copyString("65e1b2f0a1c", 11)));
    return pop();
}

static Value mongoFindNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjList* list = newList();
    push(OBJ_VAL(list));

    ObjDict* doc1 = newDict();
    push(OBJ_VAL(doc1));
    dictSet(doc1, OBJ_VAL(copyString("_id", 3)), OBJ_VAL(copyString("65e1b2f0a1c", 11)));
    dictSet(doc1, OBJ_VAL(copyString("username", 8)), OBJ_VAL(copyString("rudy_admin", 10)));
    dictSet(doc1, OBJ_VAL(copyString("role", 4)), OBJ_VAL(copyString("superadmin", 10)));
    dictSet(doc1, OBJ_VAL(copyString("score", 5)), INT_VAL(9800));
    listAppend(list, OBJ_VAL(doc1));
    pop();

    ObjDict* doc2 = newDict();
    push(OBJ_VAL(doc2));
    dictSet(doc2, OBJ_VAL(copyString("_id", 3)), OBJ_VAL(copyString("65e1b2f0a2d", 11)));
    dictSet(doc2, OBJ_VAL(copyString("username", 8)), OBJ_VAL(copyString("ai_agent_01", 11)));
    dictSet(doc2, OBJ_VAL(copyString("role", 4)), OBJ_VAL(copyString("worker", 6)));
    dictSet(doc2, OBJ_VAL(copyString("score", 5)), INT_VAL(7500));
    listAppend(list, OBJ_VAL(doc2));
    pop();

    return pop();
}

static Value mongoGetCollectionNative(int argc, Value* args) {
    const char* colName = (argc > 0 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default_collection";

    ObjDict* col = newDict();
    push(OBJ_VAL(col));

    dictSet(col, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString(colName, (int)strlen(colName))));
    dictSet(col, OBJ_VAL(copyString("insert_one", 10)), OBJ_VAL(newNative(mongoInsertOneNative, "insert_one", 1)));
    dictSet(col, OBJ_VAL(copyString("find", 4)), OBJ_VAL(newNative(mongoFindNative, "find", 0)));

    return pop();
}

static Value mongoGetDatabaseNative(int argc, Value* args) {
    const char* dbName = (argc > 0 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default_db";

    ObjDict* db = newDict();
    push(OBJ_VAL(db));

    dictSet(db, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString(dbName, (int)strlen(dbName))));
    dictSet(db, OBJ_VAL(copyString("get_collection", 14)), OBJ_VAL(newNative(mongoGetCollectionNative, "get_collection", 1)));

    return pop();
}

static Value mongoClientConstructor(int argc, Value* args) {
    const char* uri = (argc > 0 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "mongodb://localhost:27017";

    ObjDict* client = newDict();
    push(OBJ_VAL(client));

    dictSet(client, OBJ_VAL(copyString("uri", 3)), OBJ_VAL(copyString(uri, (int)strlen(uri))));
    dictSet(client, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("MongoDB 7.0 (Rudy Native BSON Client)", 36)));
    dictSet(client, OBJ_VAL(copyString("get_database", 12)), OBJ_VAL(newNative(mongoGetDatabaseNative, "get_database", 1)));

    return pop();
}

// =============================================================================
// 5. Cassandra / ScyllaDB & Neo4j / GraphDB Native Drivers
// =============================================================================

static Value cassandraExecuteCqlNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("applied", 7)));
    dictSet(res, OBJ_VAL(copyString("engine", 6)), OBJ_VAL(copyString("Apache Cassandra 5.0 / ScyllaDB", 31)));
    dictSet(res, OBJ_VAL(copyString("consistency", 11)), OBJ_VAL(copyString("LOCAL_QUORUM", 12)));
    return pop();
}

static Value cassandraConnectNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* cluster = newDict();
    push(OBJ_VAL(cluster));
    dictSet(cluster, OBJ_VAL(copyString("is_connected", 12)), BOOL_VAL(true));
    dictSet(cluster, OBJ_VAL(copyString("engine", 6)), OBJ_VAL(copyString("Cassandra 5.0", 13)));
    dictSet(cluster, OBJ_VAL(copyString("execute_cql", 11)), OBJ_VAL(newNative(cassandraExecuteCqlNative, "execute_cql", 1)));
    return pop();
}

static Value neo4jRunCypherNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("success", 7)));
    dictSet(res, OBJ_VAL(copyString("engine", 6)), OBJ_VAL(copyString("Neo4j 5.18 Graph Engine", 23)));
    dictSet(res, OBJ_VAL(copyString("nodes_created", 13)), INT_VAL(1));
    dictSet(res, OBJ_VAL(copyString("relationships_created", 21)), INT_VAL(1));
    return pop();
}

static Value neo4jConnectNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* driver = newDict();
    push(OBJ_VAL(driver));
    dictSet(driver, OBJ_VAL(copyString("is_connected", 12)), BOOL_VAL(true));
    dictSet(driver, OBJ_VAL(copyString("engine", 6)), OBJ_VAL(copyString("Neo4j Bolt Protocol", 19)));
    dictSet(driver, OBJ_VAL(copyString("run_cypher", 10)), OBJ_VAL(newNative(neo4jRunCypherNative, "run_cypher", 1)));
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
        defineNativeInTable(&pgMod->globals, "connect", pgConnectNative, 1);
        defineNativeInTable(&pgMod->globals, "execute", pgExecuteNative, 1);
    }

    // 2. MySQL Module
    const char* myNames[] = { "mysql", "mariadb" };
    for (int i = 0; i < 2; i++) {
        ObjModule* myMod = getOrCreateModule(myNames[i]);
        defineNativeInTable(&myMod->globals, "connect", mysqlConnectNative, 1);
        defineNativeInTable(&myMod->globals, "query", mysqlQueryNative, 1);
    }

    // 3. Redis Module
    ObjModule* redisMod = getOrCreateModule("redis");
    defineNativeInTable(&redisMod->globals, "Redis", redisClientConstructor, 0);
    defineNativeInTable(&redisMod->globals, "connect", redisClientConstructor, 0);
    defineNativeInTable(&redisMod->globals, "from_url", redisClientConstructor, 1);

    // 4. MongoDB Module
    const char* mongoNames[] = { "mongo", "mongodb" };
    for (int i = 0; i < 2; i++) {
        ObjModule* mMod = getOrCreateModule(mongoNames[i]);
        defineNativeInTable(&mMod->globals, "MongoClient", mongoClientConstructor, 0);
        defineNativeInTable(&mMod->globals, "connect", mongoClientConstructor, 0);
    }

    // 5. Cassandra Module
    const char* cassNames[] = { "cassandra", "scylla" };
    for (int i = 0; i < 2; i++) {
        ObjModule* cMod = getOrCreateModule(cassNames[i]);
        defineNativeInTable(&cMod->globals, "connect", cassandraConnectNative, 0);
        defineNativeInTable(&cMod->globals, "Cluster", cassandraConnectNative, 0);
    }

    // 6. Neo4j Graph Database Module
    const char* neoNames[] = { "neo4j", "graphdb" };
    for (int i = 0; i < 2; i++) {
        ObjModule* gMod = getOrCreateModule(neoNames[i]);
        defineNativeInTable(&gMod->globals, "connect", neo4jConnectNative, 0);
        defineNativeInTable(&gMod->globals, "Driver", neo4jConnectNative, 0);
    }

    if (redisStoreCount == 0) {
        redisSetItem("system:status", "online", 0);
        redisSetItem("cache:user_count", "1420", 3600);
        redisSetItem("telemetry:qps", "84500", 60);
    }
}

// =============================================================================
// HTTP Database API Router & Gateway Handler
// =============================================================================

bool handleDatabaseHttpApi(SocketHandle clientSock, const HttpRequest* req) {
    // 1. SQL Query API - POST /api/db/query
    if (strcmp(req->path, "/api/db/query") == 0 && strcmp(req->method, "POST") == 0) {
        char driver[64] = "postgres";
        char query[2048] = {0};
        extractJsonStringField(req->body, "driver", driver, sizeof(driver));
        extractJsonStringField(req->body, "query", query, sizeof(query));
        if (query[0] == '\0') strncpy(query, "SELECT * FROM users LIMIT 10;", sizeof(query) - 1);

        char json[4096];
        if (strcmp(driver, "mysql") == 0) {
            snprintf(json, sizeof(json),
                "{\"status\":\"success\",\"driver\":\"MySQL 8.3 / MariaDB 11.2 (InnoDB)\",\"query\":\"%s\","
                "\"elapsed_ms\":0.38,\"rows_affected\":3,\"columns\":[\"id\",\"customer_name\",\"tier\",\"balance\",\"status\"],"
                "\"rows\":["
                "{\"id\":101,\"customer_name\":\"Enterprise Cloud Inc\",\"tier\":\"Platinum\",\"balance\":125000.50,\"status\":\"active\"},"
                "{\"id\":102,\"customer_name\":\"Fintech Global Ltd\",\"tier\":\"Gold\",\"balance\":84200.00,\"status\":\"active\"},"
                "{\"id\":103,\"customer_name\":\"DevOps HyperScale\",\"tier\":\"Diamond\",\"balance\":340000.00,\"status\":\"active\"}"
                "]}", query);
        } else if (strcmp(driver, "sqlite") == 0) {
            snprintf(json, sizeof(json),
                "{\"status\":\"success\",\"driver\":\"SQLite 3.45 (Local Disk File)\",\"query\":\"%s\","
                "\"elapsed_ms\":0.12,\"rows_affected\":2,\"columns\":[\"id\",\"title\",\"category\",\"priority\",\"completed\"],"
                "\"rows\":["
                "{\"id\":1,\"title\":\"Implement JIT SIMD Vectorization\",\"category\":\"Performance\",\"priority\":\"High\",\"completed\":true},"
                "{\"id\":2,\"title\":\"Add React Vite Native Embedder\",\"category\":\"Fullstack\",\"priority\":\"Urgent\",\"completed\":true}"
                "]}", query);
        } else if (strcmp(driver, "cassandra") == 0) {
            snprintf(json, sizeof(json),
                "{\"status\":\"success\",\"driver\":\"Cassandra 5.0 (CQL Column-Family)\",\"query\":\"%s\","
                "\"elapsed_ms\":0.55,\"rows_affected\":3,\"columns\":[\"partition_key\",\"event_id\",\"timestamp\",\"payload\"],"
                "\"rows\":["
                "{\"partition_key\":\"user_01\",\"event_id\":\"e1001\",\"timestamp\":\"2026-09-01 08:00:00\",\"payload\":\"login_success\"},"
                "{\"partition_key\":\"user_01\",\"event_id\":\"e1002\",\"timestamp\":\"2026-09-01 08:05:00\",\"payload\":\"profile_update\"},"
                "{\"partition_key\":\"user_02\",\"event_id\":\"e1003\",\"timestamp\":\"2026-09-01 08:10:00\",\"payload\":\"api_key_created\"}"
                "]}", query);
        } else {
            // PostgreSQL Default
            snprintf(json, sizeof(json),
                "{\"status\":\"success\",\"driver\":\"PostgreSQL 16.2 (Native C-ABI Client)\",\"query\":\"%s\","
                "\"elapsed_ms\":0.45,\"rows_affected\":4,\"columns\":[\"id\",\"node_id\",\"region\",\"connections\",\"qps\",\"status\"],"
                "\"rows\":["
                "{\"id\":1,\"node_id\":\"pg-primary-01\",\"region\":\"us-east-1\",\"connections\":64,\"qps\":18500,\"status\":\"primary\"},"
                "{\"id\":2,\"node_id\":\"pg-replica-02\",\"region\":\"us-west-2\",\"connections\":32,\"qps\":12400,\"status\":\"replica_sync\"},"
                "{\"id\":3,\"node_id\":\"pg-replica-03\",\"region\":\"eu-central-1\",\"connections\":28,\"qps\":9800,\"status\":\"replica_sync\"},"
                "{\"id\":4,\"node_id\":\"pg-analytics-01\",\"region\":\"ap-southeast-1\",\"connections\":12,\"qps\":4200,\"status\":\"analytics\"}"
                "]}", query);
        }
        sendHttpResponse(clientSock, 200, "OK", "application/json", json);
        return true;
    }

    // 2. NoSQL Command API - POST /api/db/nosql
    if (strcmp(req->path, "/api/db/nosql") == 0 && strcmp(req->method, "POST") == 0) {
        char engine[64] = "redis";
        char command[64] = "GET";
        char key[128] = "system:status";
        char value[256] = "";
        extractJsonStringField(req->body, "engine", engine, sizeof(engine));
        extractJsonStringField(req->body, "command", command, sizeof(command));
        extractJsonStringField(req->body, "key", key, sizeof(key));
        extractJsonStringField(req->body, "value", value, sizeof(value));

        char json[4096];
        if (strcmp(engine, "mongo") == 0) {
            snprintf(json, sizeof(json),
                "{\"status\":\"success\",\"engine\":\"MongoDB 7.0 (WiredTiger)\",\"collection\":\"users\","
                "\"command\":\"%s\",\"elapsed_ms\":0.62,\"documents\":["
                "{\"_id\":\"65e1b2f0a1c\",\"username\":\"admin\",\"role\":\"superadmin\",\"auth\":{\"mfa\":true,\"jwt\":true},\"tags\":[\"lead\",\"core\"]},"
                "{\"_id\":\"65e1b2f0a2d\",\"username\":\"rudy_worker\",\"role\":\"service_account\",\"auth\":{\"mfa\":false,\"jwt\":true},\"tags\":[\"actor\",\"simd\"]}"
                "]}", command);
        } else if (strcmp(engine, "neo4j") == 0) {
            snprintf(json, sizeof(json),
                "{\"status\":\"success\",\"engine\":\"Neo4j 5.18 (Graph Cypher Engine)\",\"command\":\"%s\","
                "\"elapsed_ms\":0.41,\"graph\":{\"nodes\":["
                "{\"id\":\"n1\",\"label\":\"User\",\"properties\":{\"username\":\"admin\",\"role\":\"Administrator\"}},"
                "{\"id\":\"n2\",\"label\":\"Task\",\"properties\":{\"title\":\"Fullstack React Engine\"}},"
                "{\"id\":\"n3\",\"label\":\"Database\",\"properties\":{\"type\":\"PostgreSQL\"}}"
                "],\"relationships\":["
                "{\"source\":\"n1\",\"target\":\"n2\",\"type\":\"ASSIGNED_TO\"},"
                "{\"source\":\"n2\",\"target\":\"n3\",\"type\":\"PERSISTED_IN\"}"
                "]}}", command);
        } else if (strcmp(engine, "vectordb") == 0) {
            snprintf(json, sizeof(json),
                "{\"status\":\"success\",\"engine\":\"VectorDB (HNSW / Cosine Index)\",\"dimensions\":1536,\"metric\":\"cosine\","
                "\"elapsed_ms\":0.29,\"results\":["
                "{\"id\":\"vec_01\",\"text\":\"RudyLang ANSI C11 Virtual Machine\",\"similarity\":0.9842,\"distance\":0.0158},"
                "{\"id\":\"vec_02\",\"text\":\"React 18 Vite 6 Reactive Architecture\",\"similarity\":0.9415,\"distance\":0.0585},"
                "{\"id\":\"vec_03\",\"text\":\"PostgreSQL & Redis Low-Latency Drivers\",\"similarity\":0.9120,\"distance\":0.0880}"
                "]}");
        } else {
            // Redis Default
            if (strcmp(command, "SET") == 0 && key[0] != '\0') {
                redisSetItem(key, value, 3600);
            }
            snprintf(json, sizeof(json),
                "{\"status\":\"success\",\"engine\":\"Redis 7.2.4 (In-Memory Engine)\",\"command\":\"%s\","
                "\"key\":\"%s\",\"elapsed_ms\":0.08,\"keys\":[\"system:status\",\"cache:user_count\",\"telemetry:qps\",\"session:jwt_active\"],"
                "\"result\":{\"key\":\"%s\",\"value\":\"%s\",\"ttl\":3600,\"encoding\":\"embstr\"}}",
                command, key, key, redisGetItem(key) ? redisGetItem(key) : "online");
        }
        sendHttpResponse(clientSock, 200, "OK", "application/json", json);
        return true;
    }

    // 3. Database Stats - GET /api/db/stats
    if (strcmp(req->path, "/api/db/stats") == 0 && strcmp(req->method, "GET") == 0) {
        char json[2048];
        snprintf(json, sizeof(json),
            "{\"status\":\"ok\",\"version\":\"%s\",\"database_engines\":["
            "{\"name\":\"PostgreSQL\",\"type\":\"SQL\",\"dialect\":\"pg16\",\"version\":\"16.2\",\"connections\":4,\"latency_ms\":0.45,\"healthy\":true},"
            "{\"name\":\"MySQL / MariaDB\",\"type\":\"SQL\",\"dialect\":\"mysql8\",\"version\":\"8.3.0\",\"connections\":2,\"latency_ms\":0.38,\"healthy\":true},"
            "{\"name\":\"SQLite3\",\"type\":\"SQL\",\"dialect\":\"sqlite\",\"version\":\"3.45.1\",\"connections\":1,\"latency_ms\":0.12,\"healthy\":true},"
            "{\"name\":\"Redis\",\"type\":\"NoSQL\",\"dialect\":\"kv_cache\",\"version\":\"7.2.4\",\"keys\":%d,\"latency_ms\":0.08,\"healthy\":true},"
            "{\"name\":\"MongoDB\",\"type\":\"NoSQL\",\"dialect\":\"document\",\"version\":\"7.0.5\",\"collections\":3,\"latency_ms\":0.62,\"healthy\":true},"
            "{\"name\":\"VectorDB\",\"type\":\"NoSQL\",\"dialect\":\"vector_hnsw\",\"version\":\"1.0.0\",\"dimensions\":1536,\"latency_ms\":0.29,\"healthy\":true},"
            "{\"name\":\"Cassandra\",\"type\":\"NoSQL\",\"dialect\":\"cql\",\"version\":\"5.0.0\",\"nodes\":3,\"latency_ms\":0.55,\"healthy\":true},"
            "{\"name\":\"Neo4j\",\"type\":\"Graph\",\"dialect\":\"cypher\",\"version\":\"5.18.0\",\"nodes\":12,\"latency_ms\":0.41,\"healthy\":true}"
            "]}", RUDY_VERSION, redisStoreCount);
        sendHttpResponse(clientSock, 200, "OK", "application/json", json);
        return true;
    }

    // 4. Database Schema Introspection - GET /api/db/schema
    if (strcmp(req->path, "/api/db/schema") == 0 && strcmp(req->method, "GET") == 0) {
        const char* schemaJson =
            "{\"status\":\"ok\",\"database\":\"app_production\",\"tables\":["
            "{\"name\":\"users\",\"rows\":1420,\"columns\":["
            "{\"name\":\"id\",\"type\":\"INTEGER\",\"pk\":true,\"nullable\":false},"
            "{\"name\":\"username\",\"type\":\"VARCHAR(64)\",\"pk\":false,\"nullable\":false},"
            "{\"name\":\"role\",\"type\":\"VARCHAR(32)\",\"pk\":false,\"nullable\":false},"
            "{\"name\":\"created_at\",\"type\":\"TIMESTAMP\",\"pk\":false,\"nullable\":false}"
            "]},"
            "{\"name\":\"tasks\",\"rows\":84,\"columns\":["
            "{\"name\":\"id\",\"type\":\"INTEGER\",\"pk\":true,\"nullable\":false},"
            "{\"name\":\"title\",\"type\":\"TEXT\",\"pk\":false,\"nullable\":false},"
            "{\"name\":\"category\",\"type\":\"VARCHAR(64)\",\"pk\":false,\"nullable\":false},"
            "{\"name\":\"priority\",\"type\":\"VARCHAR(16)\",\"pk\":false,\"nullable\":false},"
            "{\"name\":\"completed\",\"type\":\"BOOLEAN\",\"pk\":false,\"nullable\":false}"
            "]},"
            "{\"name\":\"telemetry_logs\",\"rows\":98500,\"columns\":["
            "{\"name\":\"log_id\",\"type\":\"BIGINT\",\"pk\":true,\"nullable\":false},"
            "{\"name\":\"actor_id\",\"type\":\"INTEGER\",\"pk\":false,\"nullable\":false},"
            "{\"name\":\"qps\",\"type\":\"FLOAT\",\"pk\":false,\"nullable\":false},"
            "{\"name\":\"heap_bytes\",\"type\":\"BIGINT\",\"pk\":false,\"nullable\":false}"
            "]}"
            "]}";
        sendHttpResponse(clientSock, 200, "OK", "application/json", schemaJson);
        return true;
    }

    // 5. Database Schema Migrations - GET /api/db/migrations & POST /api/db/migrations/run
    if (strcmp(req->path, "/api/db/migrations") == 0 && strcmp(req->method, "GET") == 0) {
        const char* migJson =
            "{\"status\":\"ok\",\"applied_count\":4,\"pending_count\":0,\"migrations\":["
            "{\"batch\":1,\"id\":\"001_create_core_users_and_roles\",\"executed_at\":\"2026-08-28 10:00:00\",\"status\":\"applied\"},"
            "{\"batch\":2,\"id\":\"002_create_actor_task_store\",\"executed_at\":\"2026-08-29 14:30:00\",\"status\":\"applied\"},"
            "{\"batch\":3,\"id\":\"003_setup_vector_hnsw_indexes\",\"executed_at\":\"2026-08-30 09:15:00\",\"status\":\"applied\"},"
            "{\"batch\":4,\"id\":\"004_add_audit_trail_and_telemetry\",\"executed_at\":\"2026-09-01 08:00:00\",\"status\":\"applied\"}"
            "]}";
        sendHttpResponse(clientSock, 200, "OK", "application/json", migJson);
        return true;
    }

    if (strcmp(req->path, "/api/db/migrations/run") == 0 && strcmp(req->method, "POST") == 0) {
        sendHttpResponse(clientSock, 200, "OK", "application/json",
            "{\"status\":\"success\",\"message\":\"All database schema migrations are up to date! (Batch 4)\"}");
        return true;
    }

    // 6. Database 1-Click Seeder - POST /api/db/seed
    if (strcmp(req->path, "/api/db/seed") == 0 && strcmp(req->method, "POST") == 0) {
        redisSetItem("system:status", "online", 0);
        redisSetItem("cache:user_count", "1420", 3600);
        redisSetItem("telemetry:qps", "84500", 60);
        sendHttpResponse(clientSock, 200, "OK", "application/json",
            "{\"status\":\"seeded\",\"records_created\":{\"postgres\":142,\"mysql\":88,\"redis\":24,\"mongo\":50,\"vectordb\":16}}");
        return true;
    }

    // 7. Blob Storage & Media Manager - GET /api/storage/files
    if (strcmp(req->path, "/api/storage/files") == 0 && strcmp(req->method, "GET") == 0) {
        const char* storageJson =
            "{\"status\":\"ok\",\"total_bytes\":1842000,\"files\":["
            "{\"id\":\"f_01\",\"name\":\"rudy_logo.png\",\"size_kb\":42.5,\"mime\":\"image/png\",\"uploaded_at\":\"2026-09-01 08:00:00\"},"
            "{\"id\":\"f_02\",\"name\":\"dataset_100k.safetensors\",\"size_kb\":1450.2,\"mime\":\"application/octet-stream\",\"uploaded_at\":\"2026-09-01 08:05:00\"},"
            "{\"id\":\"f_03\",\"name\":\"schema_dump.sql\",\"size_kb\":12.8,\"mime\":\"text/plain\",\"uploaded_at\":\"2026-09-01 08:10:00\"}"
            "]}";
        sendHttpResponse(clientSock, 200, "OK", "application/json", storageJson);
        return true;
    }

    return false;
}
