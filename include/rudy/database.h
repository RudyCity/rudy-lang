#ifndef RUDY_DATABASE_H
#define RUDY_DATABASE_H

#include "rudy/common.h"
#include "rudy/value.h"

// Initialize and register all SQL & NoSQL database modules
void initDatabaseModules(void);

// Core database constructors & utilities
Value createPostgresModule(void);
Value createMySQLModule(void);
Value createRedisModule(void);
Value createMongoModule(void);

#endif // RUDY_DATABASE_H
