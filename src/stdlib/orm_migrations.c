#include "rudy/stdlib/orm_migrations.h"
#include "rudy/stdlib/sqlite_native.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_MIGRATIONS 64
static OrmMigration g_migrations[MAX_MIGRATIONS];
static int g_migrationCount = 0;
static OrmConnectionPool g_pool = {"localhost", 5432, 10, 0};

#define MIGRATIONS_TABLE_SQL \
    "CREATE TABLE IF NOT EXISTS schema_migrations (" \
    "id TEXT PRIMARY KEY, name TEXT NOT NULL, " \
    "applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"

bool ormRegisterMigration(const char* id, const char* name, const char* upSql, const char* downSql) {
    if (g_migrationCount >= MAX_MIGRATIONS) {
        runtimeError("orm.migration(): the migration registry is full (%d entries)", MAX_MIGRATIONS);
        return false;
    }
    const char* mId = id ? id : "001";
    const char* mName = name ? name : "migration";
    const char* mUp = upSql ? upSql : "";
    const char* mDown = downSql ? downSql : "";

    /* Never truncate silently: a cut-down up/down statement would execute
     * something the caller never wrote. */
    if (strlen(mId) >= sizeof(g_migrations[0].id)) {
        runtimeError("orm.migration(): id is too long (max %d characters)", (int)sizeof(g_migrations[0].id) - 1);
        return false;
    }
    if (strlen(mName) >= sizeof(g_migrations[0].name)) {
        runtimeError("orm.migration(): name is too long (max %d characters)", (int)sizeof(g_migrations[0].name) - 1);
        return false;
    }
    if (strlen(mUp) >= sizeof(g_migrations[0].upSql)) {
        runtimeError("orm.migration(): up SQL is too long (max %d characters); split it into more migrations",
                     (int)sizeof(g_migrations[0].upSql) - 1);
        return false;
    }
    if (strlen(mDown) >= sizeof(g_migrations[0].downSql)) {
        runtimeError("orm.migration(): down SQL is too long (max %d characters); split it into more migrations",
                     (int)sizeof(g_migrations[0].downSql) - 1);
        return false;
    }

    OrmMigration* m = &g_migrations[g_migrationCount++];
    memset(m, 0, sizeof(*m));
    snprintf(m->id, sizeof(m->id), "%s", mId);
    snprintf(m->name, sizeof(m->name), "%s", mName);
    snprintf(m->upSql, sizeof(m->upSql), "%s", mUp);
    snprintf(m->downSql, sizeof(m->downSql), "%s", mDown);
    m->isApplied = false;
    return true;
}

static bool migrationRowHasId(Value rows, const char* id) {
    if (!IS_LIST(rows) || !id) return false;
    ObjList* list = AS_LIST(rows);
    for (int i = 0; i < list->items.count; i++) {
        Value row = list->items.values[i];
        if (!IS_DICT(row)) continue;
        Value v;
        if (dictGetByCString(AS_DICT(row), "id", &v) && IS_STRING(v) &&
            strcmp(objStringChars(AS_STRING(v)), id) == 0) {
            return true;
        }
    }
    return false;
}

/* Open the migration database, or report why it could not be opened. */
static void* migrationOpenDb(const char* dbPath, char* err, size_t errLen) {
    if (!sqliteNativeAvailable()) {
        runtimeError("orm migrations need the native SQLite engine; no SQLite library was found "
                     "(Windows: winsqlite3.dll, Linux/macOS: libsqlite3)");
        return NULL;
    }
    const char* path = (dbPath && *dbPath) ? dbPath : ":memory:";
    void* db = sqliteNativeOpen(path, err, errLen);
    if (!db) {
        runtimeError("orm migration database '%s' cannot be opened: %s", path, err);
        return NULL;
    }
    if (!sqliteNativeExecute(db, MIGRATIONS_TABLE_SQL, 0, NULL, NULL, err, errLen)) {
        sqliteNativeClose(db);
        runtimeError("orm migrations: cannot create schema_migrations: %s", err);
        return NULL;
    }
    return db;
}

int ormRunMigrations(const char* dbPath) {
    char err[512] = {0};
    void* db = migrationOpenDb(dbPath, err, sizeof(err));
    if (!db) return 0;

    Value rows = sqliteNativeQuery(db, "SELECT id FROM schema_migrations", 0, NULL, err, sizeof(err));
    if (IS_NONE(rows)) {
        sqliteNativeClose(db);
        runtimeError("orm migrations: %s", err);
        return 0;
    }
    push(rows); /* rooted across the loop's allocations */

    int applied = 0;
    for (int i = 0; i < g_migrationCount; i++) {
        OrmMigration* m = &g_migrations[i];
        if (migrationRowHasId(rows, m->id)) {
            m->isApplied = true;
            continue;
        }
        if (!sqliteNativeExecute(db, "BEGIN", 0, NULL, NULL, err, sizeof(err))) {
            pop();
            sqliteNativeClose(db);
            runtimeError("orm migrations: BEGIN failed: %s", err);
            return applied;
        }
        if (m->upSql[0] &&
            !sqliteNativeExecute(db, m->upSql, 0, NULL, NULL, err, sizeof(err))) {
            sqliteNativeExecute(db, "ROLLBACK", 0, NULL, NULL, NULL, 0);
            pop();
            sqliteNativeClose(db);
            runtimeError("orm migration '%s' (%s) failed: %s", m->id, m->name, err);
            return applied;
        }

        Value idVal = OBJ_VAL(copyString(m->id, (int)strlen(m->id)));
        push(idVal);
        Value nameVal = OBJ_VAL(copyString(m->name, (int)strlen(m->name)));
        push(nameVal);
        Value params[2] = { idVal, nameVal };
        bool recorded = sqliteNativeExecute(
            db, "INSERT INTO schema_migrations (id, name) VALUES (?, ?)",
            2, params, NULL, err, sizeof(err));
        pop();
        pop();

        if (!recorded) {
            sqliteNativeExecute(db, "ROLLBACK", 0, NULL, NULL, NULL, 0);
            pop();
            sqliteNativeClose(db);
            runtimeError("orm migration '%s' could not be recorded: %s", m->id, err);
            return applied;
        }
        if (!sqliteNativeExecute(db, "COMMIT", 0, NULL, NULL, err, sizeof(err))) {
            pop();
            sqliteNativeClose(db);
            runtimeError("orm migration '%s': COMMIT failed: %s", m->id, err);
            return applied;
        }
        m->isApplied = true;
        applied++;
    }

    pop();
    sqliteNativeClose(db);
    return applied;
}

int ormRollbackMigration(const char* dbPath) {
    char err[512] = {0};
    void* db = migrationOpenDb(dbPath, err, sizeof(err));
    if (!db) return 0;

    Value rows = sqliteNativeQuery(db,
        "SELECT id FROM schema_migrations ORDER BY applied_at DESC, rowid DESC LIMIT 1",
        0, NULL, err, sizeof(err));
    if (IS_NONE(rows)) {
        sqliteNativeClose(db);
        runtimeError("orm rollback: %s", err);
        return 0;
    }
    if (!IS_LIST(rows) || AS_LIST(rows)->items.count == 0) {
        sqliteNativeClose(db);
        return 0;
    }

    char lastId[64] = {0};
    Value firstRow = AS_LIST(rows)->items.values[0];
    if (IS_DICT(firstRow)) {
        Value idVal;
        if (dictGetByCString(AS_DICT(firstRow), "id", &idVal) && IS_STRING(idVal)) {
            snprintf(lastId, sizeof(lastId), "%s", objStringChars(AS_STRING(idVal)));
        }
    }
    if (lastId[0] == '\0') {
        sqliteNativeClose(db);
        return 0;
    }

    OrmMigration* target = NULL;
    for (int i = 0; i < g_migrationCount; i++) {
        if (strcmp(g_migrations[i].id, lastId) == 0) { target = &g_migrations[i]; break; }
    }
    if (!target) {
        sqliteNativeClose(db);
        runtimeError("orm rollback: migration '%s' is applied but was not registered in this process; "
                     "register it before rolling back so its down SQL is available", lastId);
        return 0;
    }

    if (target->downSql[0] == '\0') {
        sqliteNativeClose(db);
        runtimeError("orm rollback: migration '%s' (%s) has no down SQL; refusing to report a rollback "
                     "that would undo nothing", target->id, target->name);
        return 0;
    }

    if (!sqliteNativeExecute(db, "BEGIN", 0, NULL, NULL, err, sizeof(err))) {
        sqliteNativeClose(db);
        runtimeError("orm rollback: BEGIN failed: %s", err);
        return 0;
    }
    if (target->downSql[0] &&
        !sqliteNativeExecute(db, target->downSql, 0, NULL, NULL, err, sizeof(err))) {
        sqliteNativeExecute(db, "ROLLBACK", 0, NULL, NULL, NULL, 0);
        sqliteNativeClose(db);
        runtimeError("orm rollback '%s' failed: %s", target->id, err);
        return 0;
    }

    Value idVal = OBJ_VAL(copyString(target->id, (int)strlen(target->id)));
    push(idVal);
    Value params[1] = { idVal };
    bool removed = sqliteNativeExecute(db, "DELETE FROM schema_migrations WHERE id = ?",
                                       1, params, NULL, err, sizeof(err));
    pop();

    if (!removed || !sqliteNativeExecute(db, "COMMIT", 0, NULL, NULL, err, sizeof(err))) {
        sqliteNativeExecute(db, "ROLLBACK", 0, NULL, NULL, NULL, 0);
        sqliteNativeClose(db);
        runtimeError("orm rollback '%s': %s", target->id, err);
        return 0;
    }

    target->isApplied = false;
    sqliteNativeClose(db);
    return 1;
}

static bool migrationRowAppliedAt(Value rows, const char* id, Value* outAt) {
    if (!IS_LIST(rows) || !id) return false;
    ObjList* list = AS_LIST(rows);
    for (int i = 0; i < list->items.count; i++) {
        Value row = list->items.values[i];
        if (!IS_DICT(row)) continue;
        ObjDict* rd = AS_DICT(row);
        Value idVal;
        if (!dictGetByCString(rd, "id", &idVal) || !IS_STRING(idVal)) continue;
        if (strcmp(objStringChars(AS_STRING(idVal)), id) != 0) continue;
        Value atVal;
        if (dictGetByCString(rd, "applied_at", &atVal)) {
            *outAt = atVal;
            return true;
        }
        return false;
    }
    return false;
}

Value ormGetMigrationStatus(const char* dbPath) {
    /* With a database path, report what that database actually recorded
     * (including the recorded timestamp), never an in-process guess. */
    Value recorded = NONE_VAL;
    bool haveRecorded = false;
    if (dbPath && *dbPath && sqliteNativeAvailable()) {
        char err[512] = {0};
        void* db = sqliteNativeOpen(dbPath, err, sizeof(err));
        if (db) {
            Value rows = sqliteNativeQuery(db, "SELECT id, applied_at FROM schema_migrations", 0, NULL, err, sizeof(err));
            if (!IS_NONE(rows)) {
                recorded = rows;
                haveRecorded = true;
                for (int i = 0; i < g_migrationCount; i++) {
                    g_migrations[i].isApplied = migrationRowHasId(rows, g_migrations[i].id);
                }
            }
            sqliteNativeClose(db);
        }
    }
    if (haveRecorded) push(recorded); /* rooted across the list build */

    ObjList* list = newList();
    push(OBJ_VAL(list));

    for (int i = 0; i < g_migrationCount; i++) {
        const OrmMigration* m = &g_migrations[i];
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSetByCString(d, "id", OBJ_VAL(copyString(m->id, (int)strlen(m->id))));
        dictSetByCString(d, "name", OBJ_VAL(copyString(m->name, (int)strlen(m->name))));
        dictSet(d, OBJ_VAL(copyString("applied", 7)), BOOL_VAL(m->isApplied));
        if (haveRecorded) {
            Value atVal = NONE_VAL;
            if (migrationRowAppliedAt(recorded, m->id, &atVal)) {
                dictSetByCString(d, "applied_at", atVal);
            }
        }
        listAppend(list, OBJ_VAL(d));
        pop();
    }
    Value result = pop();
    if (haveRecorded) pop();
    return result;
}

Value ormDeclareRelation(const char* relationType, const char* targetModel, const char* foreignKey) {
    ObjDict* rel = newDict();
    push(OBJ_VAL(rel));
    dictSetByCString(rel, "type", OBJ_VAL(copyString(relationType ? relationType : "has_many", (int)strlen(relationType ? relationType : "has_many"))));
    dictSetByCString(rel, "model", OBJ_VAL(copyString(targetModel ? targetModel : "Target", (int)strlen(targetModel ? targetModel : "Target"))));
    dictSetByCString(rel, "foreign_key", OBJ_VAL(copyString(foreignKey ? foreignKey : "id", (int)strlen(foreignKey ? foreignKey : "id"))));
    return pop();
}

Value ormInitConnectionPool(const char* host, int port, int maxConn) {
    strncpy(g_pool.host, host ? host : "localhost", sizeof(g_pool.host) - 1);
    g_pool.host[sizeof(g_pool.host) - 1] = '\0';
    g_pool.port = port > 0 ? port : 5432;
    g_pool.maxConnections = maxConn > 0 ? maxConn : 10;
    g_pool.activeConnections = 0;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "host", OBJ_VAL(copyString(g_pool.host, (int)strlen(g_pool.host))));
    dictSet(d, OBJ_VAL(copyString("port", 4)), INT_VAL(g_pool.port));
    dictSet(d, OBJ_VAL(copyString("max_connections", 15)), INT_VAL(g_pool.maxConnections));
    /* This helper only describes connection intent. It never opened a socket,
     * so it must not claim to be connected: use db.pool(...) for a real pool. */
    dictSetByCString(d, "status", OBJ_VAL(copyString("descriptor", 10)));
    dictSetByCString(d, "simulated", BOOL_VAL(true));
    dictSetByCString(d, "real_pool", BOOL_VAL(false));
    {
        const char* note = "metadata only; call db.pool({...}) for a real pooled connection";
        dictSetByCString(d, "note", OBJ_VAL(copyString(note, (int)strlen(note))));
    }
    return pop();
}
