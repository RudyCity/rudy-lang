#ifndef RUDY_DATABASE_H
#define RUDY_DATABASE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// Initialize and register all SQL & NoSQL database modules
void initDatabaseModules(void);

// `with db.transaction(conn) as tx:` wrapper. Begins on __enter__, commits on a
// normal exit and rolls back when the body raised. `tx.commit()` /
// `tx.rollback()` end the transaction early.
bool dbTransactionDispatchMethod(Value receiver, const char* methodName, int argCount,
                                 Value* args, Value* outResult);

// Method dispatch for connection handles: wire client when a socket is open,
// in-memory simulation otherwise.
bool redisConnDispatch(Value receiver, const char* methodName, int argCount,
                       Value* args, Value* outResult);
bool pgConnDispatch(Value receiver, const char* methodName, int argCount,
                    Value* args, Value* outResult);
bool mysqlConnDispatch(Value receiver, const char* methodName, int argCount,
                       Value* args, Value* outResult);
bool mongoConnDispatch(Value receiver, const char* methodName, int argCount,
                       Value* args, Value* outResult);
bool mongoDbDispatch(Value receiver, const char* methodName, int argCount,
                     Value* args, Value* outResult);
bool mongoCollectionDispatch(Value receiver, const char* methodName, int argCount,
                             Value* args, Value* outResult);
bool cassandraConnDispatch(Value receiver, const char* methodName, int argCount,
                           Value* args, Value* outResult);
bool neo4jConnDispatch(Value receiver, const char* methodName, int argCount,
                       Value* args, Value* outResult);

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
