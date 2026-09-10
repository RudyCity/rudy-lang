#include "rudy/stdlib/orm_migrations.h"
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

bool ormRegisterMigration(const char* id, const char* name, const char* upSql, const char* downSql) {
    if (g_migrationCount >= MAX_MIGRATIONS) return false;
    OrmMigration* m = &g_migrations[g_migrationCount++];
    strncpy(m->id, id ? id : "001", sizeof(m->id) - 1);
    strncpy(m->name, name ? name : "migration", sizeof(m->name) - 1);
    strncpy(m->upSql, upSql ? upSql : "", sizeof(m->upSql) - 1);
    strncpy(m->downSql, downSql ? downSql : "", sizeof(m->downSql) - 1);
    m->isApplied = false;
    return true;
}

int ormRunMigrations(const char* dbPath) {
    (void)dbPath;
    int applied = 0;
    for (int i = 0; i < g_migrationCount; i++) {
        if (!g_migrations[i].isApplied) {
            g_migrations[i].isApplied = true;
            applied++;
        }
    }
    return applied;
}

int ormRollbackMigration(const char* dbPath) {
    (void)dbPath;
    for (int i = g_migrationCount - 1; i >= 0; i--) {
        if (g_migrations[i].isApplied) {
            g_migrations[i].isApplied = false;
            return 1;
        }
    }
    return 0;
}

Value ormGetMigrationStatus(void) {
    ObjList* list = newList();
    push(OBJ_VAL(list));

    for (int i = 0; i < g_migrationCount; i++) {
        const OrmMigration* m = &g_migrations[i];
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(copyString("id", 2)), OBJ_VAL(copyString(m->id, (int)strlen(m->id))));
        dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString(m->name, (int)strlen(m->name))));
        dictSet(d, OBJ_VAL(copyString("applied", 7)), BOOL_VAL(m->isApplied));
        listAppend(list, OBJ_VAL(d));
        pop();
    }
    return pop();
}

Value ormDeclareRelation(const char* relationType, const char* targetModel, const char* foreignKey) {
    ObjDict* rel = newDict();
    push(OBJ_VAL(rel));
    dictSet(rel, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString(relationType ? relationType : "has_many", (int)strlen(relationType ? relationType : "has_many"))));
    dictSet(rel, OBJ_VAL(copyString("model", 5)), OBJ_VAL(copyString(targetModel ? targetModel : "Target", (int)strlen(targetModel ? targetModel : "Target"))));
    dictSet(rel, OBJ_VAL(copyString("foreign_key", 11)), OBJ_VAL(copyString(foreignKey ? foreignKey : "id", (int)strlen(foreignKey ? foreignKey : "id"))));
    return pop();
}

Value ormInitConnectionPool(const char* host, int port, int maxConn) {
    strncpy(g_pool.host, host ? host : "localhost", sizeof(g_pool.host) - 1);
    g_pool.port = port > 0 ? port : 5432;
    g_pool.maxConnections = maxConn > 0 ? maxConn : 10;
    g_pool.activeConnections = 1;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("host", 4)), OBJ_VAL(copyString(g_pool.host, (int)strlen(g_pool.host))));
    dictSet(d, OBJ_VAL(copyString("port", 4)), INT_VAL(g_pool.port));
    dictSet(d, OBJ_VAL(copyString("max_connections", 15)), INT_VAL(g_pool.maxConnections));
    dictSet(d, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("connected", 9)));
    return pop();
}
