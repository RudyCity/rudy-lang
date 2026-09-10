#ifndef RUDY_DATABASE_H
#define RUDY_DATABASE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// Initialize and register all SQL & NoSQL database modules
void initDatabaseModules(void);

// Core database constructors & module initializers
Value createPostgresModule(void);
Value createMySQLModule(void);
Value createRedisModule(void);
Value createMongoModule(void);
Value createCassandraModule(void);
Value createNeo4jModule(void);

#ifdef __cplusplus
}
#endif

#endif // RUDY_DATABASE_H
