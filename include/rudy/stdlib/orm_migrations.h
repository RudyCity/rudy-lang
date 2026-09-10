#ifndef RUDY_ORM_MIGRATIONS_H
#define RUDY_ORM_MIGRATIONS_H

#include "rudy/common.h"
#include "rudy/core/value.h"

typedef struct {
    char id[32];
    char name[64];
    char upSql[512];
    char downSql[512];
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
Value ormGetMigrationStatus(void);

// Relationships & Pool
Value ormDeclareRelation(const char* relationType, const char* targetModel, const char* foreignKey);
Value ormInitConnectionPool(const char* host, int port, int maxConn);

#endif // RUDY_ORM_MIGRATIONS_H
