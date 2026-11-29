#ifndef RUDY_DB_WIRE_H
#define RUDY_DB_WIRE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Minimal wire clients for Redis (RESP2) and PostgreSQL (v3 simple query).
 * Sockets are plain blocking TCP with a configurable timeout; no third-party
 * dependency. Values returned to Rudy are built with the normal object API, so
 * callers must keep the VM alive (they do - these run inside natives). */

typedef struct DbWire DbWire;

DbWire* dbWireOpen(const char* host, int port, int timeoutMs, char* err, size_t errLen);
void dbWireFree(DbWire* wire);
bool dbWireAlive(DbWire* wire);

/* --- Redis ------------------------------------------------------------- */
bool redisWireCommand(DbWire* wire, int argc, const char** argv, char* err, size_t errLen);
/* Reads one reply into *out: string, int64, list, or NONE_VAL for nil. */
bool redisWireReply(DbWire* wire, Value* out, char* err, size_t errLen);

/* --- PostgreSQL -------------------------------------------------------- */
/* Performs startup + authentication. Supports trust, cleartext and md5;
 * returns false with a message for SCRAM or other methods. */
bool pgWireStartup(DbWire* wire, const char* user, const char* password,
                   const char* database, char* err, size_t errLen);
/* Runs a simple-protocol query and returns
 * {status, command, columns:[...], rows:[{col: value}], row_count}. */
bool pgWireQuery(DbWire* wire, const char* sql, Value* out, char* err, size_t errLen);

/* --- MySQL / MariaDB --------------------------------------------------- */
/* Handshake + authentication (mysql_native_password, caching_sha2_password
 * fast auth, mysql_clear_password) and COM_QUERY. */
bool mysqlWireConnect(DbWire* wire, const char* user, const char* password,
                      const char* database, char* err, size_t errLen);
/* Runs a query; returns {status, engine, columns, rows, row_count,
 * affected_rows, command}. */
bool mysqlWireQuery(DbWire* wire, const char* sql, Value* out, char* err, size_t errLen);
void mysqlParseUrl(const char* url, char* host, size_t hostLen, int* port,
                   char* user, size_t userLen, char* password, size_t passLen,
                   char* database, size_t dbLen);

/* --- Cassandra / ScyllaDB ---------------------------------------------- */
/* CQL native protocol v4: STARTUP (no auth) + text QUERY + typed RESULT. */
bool cassandraWireConnect(DbWire* wire, const char* user, const char* password,
                          char* err, size_t errLen);
bool cassandraWireQuery(DbWire* wire, const char* sql, Value* out, char* err, size_t errLen);

/* --- Neo4j -------------------------------------------------------------- */
/* Bolt v4.4 handshake + PackStream: HELLO (basic auth), RUN, PULL. */
bool neo4jWireConnect(DbWire* wire, const char* user, const char* password,
                      char* err, size_t errLen);
bool neo4jWireQuery(DbWire* wire, const char* cypher, Value* out,
                    char* err, size_t errLen);

/* --- MongoDB ------------------------------------------------------------ */
/* Send one OP_MSG command document (already containing the command name as its
 * first field) and decode the BSON reply. */
bool mongoWireSend(DbWire* wire, const char* dbName, Value cmdDoc, Value* reply,
                   char* err, size_t errLen);
/* {<command>: <collection>, ...extra, $db: <db>} */
bool mongoWireCommand(DbWire* wire, const char* dbName, const char* command,
                      const char* collection, Value filter, Value extra,
                      Value* reply, char* err, size_t errLen);
/* SCRAM-SHA-256 authentication against `authDb` (usually "admin"). */
bool mongoWireAuthenticate(DbWire* wire, const char* authDb, const char* user,
                           const char* password, char* err, size_t errLen);

/* Parse "postgresql://user:pass@host:port/dbname". Missing parts fall back to
 * the supplied defaults. */
void pgParseUrl(const char* url, char* host, size_t hostLen, int* port,
                char* user, size_t userLen, char* password, size_t passLen,
                char* database, size_t dbLen);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_DB_WIRE_H */
