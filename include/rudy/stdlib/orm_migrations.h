#ifndef RUDY_ORM_MIGRATIONS_H
#define RUDY_ORM_MIGRATIONS_H

#include "rudy/common.h"
#include "rudy/core/value.h"

typedef struct {
    char id[32];
    char name[64];
    char upSql[2048];
    char downSql[2048];
    bool isApplied;
} OrmMigration;

typedef struct {
    char host[64];
    int port;
    int maxConnections;
    int activeConnections;
} OrmConnectionPool;

// Migration Engine
bool ormRegisterMigration(const char* id, const char* name, const char* upSql, const char* downSql);
int ormRunMigrations(const char* dbPath);
int ormRollbackMigration(const char* dbPath);
/* dbPath may be NULL to report the in-process registry only; when a path is
 * given the recorded rows in that database take precedence. */
Value ormGetMigrationStatus(const char* dbPath);

// Relationships & Pool
Value ormDeclareRelation(const char* relationType, const char* targetModel, const char* foreignKey);
Value ormInitConnectionPool(const char* host, int port, int maxConn);

#endif // RUDY_ORM_MIGRATIONS_H
