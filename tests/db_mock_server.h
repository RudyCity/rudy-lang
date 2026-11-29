#ifndef RUDY_DB_MOCK_SERVER_H
#define RUDY_DB_MOCK_SERVER_H

#ifdef __cplusplus
extern "C" {
#endif

/* Loopback mock servers used to regression-test the wire clients without an
 * external Redis/PostgreSQL. Each start function returns the bound port, or 0
 * on failure; dbMockStopAll() shuts every server down. */
int dbMockStartRedis(void);
int dbMockStartPostgres(void);
int dbMockStartMysql(void);
int dbMockStartMongo(void);
int dbMockStartCassandra(void);
int dbMockStartNeo4j(void);
void dbMockStopAll(void);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_DB_MOCK_SERVER_H */
