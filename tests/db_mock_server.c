// =============================================================================
// db_mock_server.c - loopback Redis (RESP) and PostgreSQL mock servers
// =============================================================================
// Test-only helpers: they speak just enough of each protocol for the rudy
// wire clients (db_wire.c) to be exercised over a real TCP socket. Each server
// listens on 127.0.0.1 with an ephemeral port and serves connections until
// dbMockStopAll().
// =============================================================================

#include "db_mock_server.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <process.h>
typedef SOCKET mock_socket;
#define MOCK_INVALID INVALID_SOCKET
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <pthread.h>
#include <errno.h>
typedef int mock_socket;
#define MOCK_INVALID (-1)
#endif

typedef struct {
    mock_socket listener;
    int port;
    int kind; /* 0 = redis, 1 = postgres */
#ifdef _WIN32
    HANDLE thread;
#else
    pthread_t thread;
#endif
} MockServer;

static MockServer g_redis;
static MockServer g_pg;
static MockServer g_mysql;
static MockServer g_mongo;
static MockServer g_cassandra;
static MockServer g_neo4j;
static volatile int g_stop = 0;

static void redisServe(mock_socket c);
static void pgServe(mock_socket c);
static void mysqlServe(mock_socket c);
static void mongoServe(mock_socket c);
static void cassandraServe(mock_socket c);
static void neo4jServe(mock_socket c);

static void mockClose(mock_socket s) {
#ifdef _WIN32
    closesocket(s);
#else
    close(s);
#endif
}

static int mockOpenListener(mock_socket* out) {
    mock_socket s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == MOCK_INVALID) return 0;
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char*)&one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (bind(s, (struct sockaddr*)&addr, sizeof(addr)) != 0) { mockClose(s); return 0; }
    if (listen(s, 4) != 0) { mockClose(s); return 0; }
    /* getsockname() takes int* on Winsock but socklen_t* on POSIX; using int
     * everywhere trips -Wpointer-sign on GCC/Clang builds. */
#ifdef _WIN32
    int len = (int)sizeof(addr);
#else
    socklen_t len = (socklen_t)sizeof(addr);
#endif
    if (getsockname(s, (struct sockaddr*)&addr, &len) != 0) { mockClose(s); return 0; }
    *out = s;
    return ntohs(addr.sin_port);
}

/* Read one CRLF-terminated line (without the terminator). */
static int mockReadLine(mock_socket c, char* out, int cap) {
    int n = 0;
    for (;;) {
        char ch;
        int got = recv(c, &ch, 1, 0);
        if (got <= 0) return -1;
        if (ch == '\n') break;
        if (ch == '\r') continue;
        if (n < cap - 1) out[n++] = ch;
    }
    out[n] = '\0';
    return n;
}

static int mockReadExact(mock_socket c, char* out, int len) {
    int n = 0;
    while (n < len) {
        int got = recv(c, out + n, len - n, 0);
        if (got <= 0) return -1;
        n += got;
    }
    return n;
}

/* Parse one RESP array command: returns the argument count, fills args. */
static int redisReadCommand(mock_socket c, char args[][128], int maxArgs) {
    char line[128];
    if (mockReadLine(c, line, sizeof(line)) < 0) return -1;
    if (line[0] != '*') return -1;
    int n = atoi(line + 1);
    if (n <= 0 || n > maxArgs) return -1;
    for (int i = 0; i < n; i++) {
        if (mockReadLine(c, line, sizeof(line)) < 0) return -1;
        if (line[0] != '$') return -1;
        int len = atoi(line + 1);
        if (len < 0 || len >= (int)sizeof(args[0])) return -1;
        if (mockReadExact(c, args[i], len) < 0) return -1;
        args[i][len] = '\0';
        char crlf[2];
        if (mockReadExact(c, crlf, 2) < 0) return -1;
    }
    return n;
}

/* ------------------------------- Redis ---------------------------------- */
static void redisServe(mock_socket c) {
    char store[32][2][128];
    int count = 0;
    for (;;) {
        char tokens[6][128];
        int n = redisReadCommand(c, tokens, 6);
        if (n <= 0) break;
        char cmd[128];
        snprintf(cmd, sizeof(cmd), "%s", tokens[0]);
        char args[5][128];
        int argCount = n - 1;
        for (int i = 0; i < argCount && i < 5; i++) memcpy(args[i], tokens[i + 1], sizeof(args[0]));
        for (size_t i = 0; cmd[i]; i++) if (cmd[i] >= 'a' && cmd[i] <= 'z') cmd[i] = (char)(cmd[i] - 'a' + 'A');

        if (strcmp(cmd, "PING") == 0) {
            send(c, "+PONG\r\n", 7, 0);
        } else if (strcmp(cmd, "SET") == 0 && argCount >= 2) {
            int found = -1;
            for (int i = 0; i < count; i++) if (strcmp(store[i][0], args[0]) == 0) { found = i; break; }
            if (found < 0 && count < 32) found = count++;
            if (found >= 0) {
                snprintf(store[found][0], sizeof(store[found][0]), "%s", args[0]);
                snprintf(store[found][1], sizeof(store[found][1]), "%s", args[1]);
            }
            send(c, "+OK\r\n", 5, 0);
        } else if (strcmp(cmd, "GET") == 0 && argCount >= 1) {
            const char* value = NULL;
            for (int i = 0; i < count; i++) if (strcmp(store[i][0], args[0]) == 0) { value = store[i][1]; break; }
            char out[256];
            if (value) {
                int len = (int)strlen(value);
                int h = snprintf(out, sizeof(out), "$%d\r\n%s\r\n", len, value);
                send(c, out, h, 0);
            } else {
                send(c, "$-1\r\n", 5, 0);
            }
        } else if (strcmp(cmd, "DEL") == 0 || strcmp(cmd, "EXISTS") == 0) {
            int hit = 0;
            for (int i = 0; i < count; i++) {
                if (strcmp(store[i][0], argCount ? args[0] : "") == 0) {
                    hit = 1;
                    if (strcmp(cmd, "DEL") == 0) {
                        for (int j = i; j < count - 1; j++) memcpy(store[j], store[j + 1], sizeof(store[0]));
                        count--;
                    }
                    break;
                }
            }
            char out[32];
            int h = snprintf(out, sizeof(out), ":%d\r\n", hit);
            send(c, out, h, 0);
        } else if (strcmp(cmd, "INCRBY") == 0 && argCount >= 2) {
            long value = 0;
            for (int i = 0; i < count; i++) if (strcmp(store[i][0], args[0]) == 0) value = atol(store[i][1]);
            value += atol(args[1]);
            int found = -1;
            for (int i = 0; i < count; i++) if (strcmp(store[i][0], args[0]) == 0) { found = i; break; }
            if (found < 0 && count < 32) found = count++;
            if (found >= 0) {
                snprintf(store[found][0], sizeof(store[found][0]), "%s", args[0]);
                snprintf(store[found][1], sizeof(store[found][1]), "%ld", value);
            }
            char out[32];
            int h = snprintf(out, sizeof(out), ":%ld\r\n", value);
            send(c, out, h, 0);
        } else if (strcmp(cmd, "KEYS") == 0) {
            char out[1024];
            int h = snprintf(out, sizeof(out), "*%d\r\n", count);
            for (int i = 0; i < count; i++) {
                int len = (int)strlen(store[i][0]);
                h += snprintf(out + h, sizeof(out) - (size_t)h, "$%d\r\n%s\r\n", len, store[i][0]);
            }
            send(c, out, h, 0);
        } else if (strcmp(cmd, "INFO") == 0) {
            const char* info = "# Server\r\nredis_version:7.9.9-mock\r\nconnected_clients:1\r\n";
            char out[512];
            int h = snprintf(out, sizeof(out), "$%d\r\n%s\r\n", (int)strlen(info), info);
            send(c, out, h, 0);
        } else if (strcmp(cmd, "FLUSHDB") == 0) {
            count = 0;
            send(c, "+OK\r\n", 5, 0);
        } else if (strcmp(cmd, "EXPIRE") == 0) {
            send(c, ":1\r\n", 4, 0);
        } else if (strcmp(cmd, "TTL") == 0) {
            send(c, ":42\r\n", 5, 0);
        } else if (strcmp(cmd, "SELECT") == 0) {
            send(c, "+OK\r\n", 5, 0);
        } else {
            send(c, "-ERR unknown command\r\n", 22, 0);
        }
    }
}

/* ----------------------------- PostgreSQL ------------------------------- */
static void pgSendMessage(mock_socket c, char type, const char* payload, int len) {
    char header[5];
    header[0] = type;
    header[1] = (char)((len + 4) >> 24);
    header[2] = (char)((len + 4) >> 16);
    header[3] = (char)((len + 4) >> 8);
    header[4] = (char)(len + 4);
    send(c, header, 5, 0);
    if (len > 0) send(c, payload, len, 0);
}

static void pgServe(mock_socket c) {
    char buf[8192];
    /* Startup packet: length (4) + protocol (4) + parameters. */
    int n = (int)recv(c, buf, 4, 0);
    if (n != 4) return;
    unsigned int len = ((unsigned char)buf[0] << 24) | ((unsigned char)buf[1] << 16) |
                       ((unsigned char)buf[2] << 8) | (unsigned char)buf[3];
    if (len < 8 || len > sizeof(buf)) return;
    int got = 0;
    while (got < (int)len - 4) {
        int r = (int)recv(c, buf + got, (int)len - 4 - got, 0);
        if (r <= 0) return;
        got += r;
    }
    /* AuthenticationOk (trust) + ReadyForQuery. */
    char auth[4] = { 0, 0, 0, 0 };
    pgSendMessage(c, 'R', auth, 4);
    pgSendMessage(c, 'Z', "I", 1);

    for (;;) {
        n = (int)recv(c, buf, 5, 0);
        if (n != 5) break;
        char type = buf[0];
        unsigned int mlen = ((unsigned char)buf[1] << 24) | ((unsigned char)buf[2] << 16) |
                            ((unsigned char)buf[3] << 8) | (unsigned char)buf[4];
        if (mlen < 4 || mlen > sizeof(buf)) break;
        int body = 0;
        while (body < (int)mlen - 4) {
            int r = (int)recv(c, buf + body, (int)mlen - 4 - body, 0);
            if (r <= 0) break;
            body += r;
        }
        if (type == 'X') break;
        if (type != 'Q') {
            pgSendMessage(c, 'Z', "I", 1);
            continue;
        }
        buf[body] = '\0';
        int isSelect = (buf[0] == 'S' || buf[0] == 's');
        if (isSelect) {
            /* RowDescription: one int4 column "n" */
            char t[64];
            int p = 0;
            t[p++] = 0; t[p++] = 1;             /* 1 field */
            memcpy(t + p, "n", 2); p += 2;
            t[p++] = 0; t[p++] = 0; t[p++] = 0; t[p++] = 0; /* table oid */
            t[p++] = 0; t[p++] = 0;                          /* column number */
            t[p++] = 0; t[p++] = 0; t[p++] = 0; t[p++] = 23; /* type oid int4 */
            t[p++] = 0; t[p++] = 4;                          /* type len */
            t[p++] = 0xFF; t[p++] = 0xFF; t[p++] = 0xFF; t[p++] = 0xFF; /* typmod -1 */
            t[p++] = 0; t[p++] = 0;                          /* format text */
            pgSendMessage(c, 'T', t, p);

            char d[16];
            int q = 0;
            d[q++] = 0; d[q++] = 1;      /* 1 column */
            d[q++] = 0; d[q++] = 0; d[q++] = 0; d[q++] = 2; /* value length 2 */
            d[q++] = '4'; d[q++] = '2';
            pgSendMessage(c, 'D', d, q);
            pgSendMessage(c, 'C', "SELECT 1", 8);
        } else {
            pgSendMessage(c, 'C', "OK", 2);
        }
        pgSendMessage(c, 'Z', "I", 1);
    }
}

/* ------------------------------- Threads -------------------------------- */
static void serveLoop(MockServer* server) {
    while (!g_stop) {
        fd_set readSet;
        FD_ZERO(&readSet);
        FD_SET(server->listener, &readSet);
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 100000;
        int sel = select((int)server->listener + 1, &readSet, NULL, NULL, &tv);
        if (sel <= 0) continue;
        mock_socket client = accept(server->listener, NULL, NULL);
        if (client == MOCK_INVALID) continue;
        if (server->kind == 0) redisServe(client);
        else if (server->kind == 1) pgServe(client);
        else if (server->kind == 2) mysqlServe(client);
        else if (server->kind == 3) mongoServe(client);
        else if (server->kind == 4) cassandraServe(client);
        else neo4jServe(client);
        mockClose(client);
    }
}

#ifdef _WIN32
static unsigned __stdcall mockThreadMain(void* arg) {
    serveLoop((MockServer*)arg);
    return 0;
}
#else
static void* mockThreadMain(void* arg) {
    serveLoop((MockServer*)arg);
    return NULL;
}
#endif

static int startServer(MockServer* server, int kind) {
#ifdef _WIN32
    static int winsockReady = 0;
    if (!winsockReady) {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return 0;
        winsockReady = 1;
    }
#endif
    memset(server, 0, sizeof(*server));
    server->kind = kind;
    server->port = mockOpenListener(&server->listener);
    if (server->port <= 0) return 0;
#ifdef _WIN32
    server->thread = (HANDLE)_beginthreadex(NULL, 0, mockThreadMain, server, 0, NULL);
    if (!server->thread) return 0;
#else
    if (pthread_create(&server->thread, NULL, mockThreadMain, server) != 0) return 0;
    pthread_detach(server->thread);
#endif
    return server->port;
}

static void stopServer(MockServer* server) {
    if (server->listener != MOCK_INVALID) {
        mockClose(server->listener);
        server->listener = MOCK_INVALID;
    }
    server->port = 0;
}

int dbMockStartRedis(void) { return startServer(&g_redis, 0); }
int dbMockStartPostgres(void) { return startServer(&g_pg, 1); }
int dbMockStartMysql(void) { return startServer(&g_mysql, 2); }
int dbMockStartMongo(void) { return startServer(&g_mongo, 3); }
int dbMockStartCassandra(void) { return startServer(&g_cassandra, 4); }
int dbMockStartNeo4j(void) { return startServer(&g_neo4j, 5); }

void dbMockStopAll(void) {
    g_stop = 1;
    stopServer(&g_redis);
    stopServer(&g_pg);
    stopServer(&g_mysql);
    stopServer(&g_mongo);
    stopServer(&g_cassandra);
    stopServer(&g_neo4j);
}

/* ------------------------------- MySQL ---------------------------------- */
static void mysqlSendPacket(mock_socket c, unsigned char seq, const char* payload, int len) {
    char header[4];
    header[0] = (char)(len & 0xFF);
    header[1] = (char)((len >> 8) & 0xFF);
    header[2] = (char)((len >> 16) & 0xFF);
    header[3] = (char)seq;
    send(c, header, 4, 0);
    if (len > 0) send(c, payload, len, 0);
}

static int mysqlReadPacket(mock_socket c, unsigned char* seq, char* payload, int cap) {
    char header[4];
    if (mockReadExact(c, header, 4) < 0) return -1;
    int len = (unsigned char)header[0] | ((unsigned char)header[1] << 8) | ((unsigned char)header[2] << 16);
    *seq = (unsigned char)header[3];
    if (len > cap) return -1;
    if (len > 0 && mockReadExact(c, payload, len) < 0) return -1;
    return len;
}

static void mysqlServe(mock_socket c) {
    /* MySQL capability bytes are 0xFF; a constant cast to char trips MSVC C4310. */
    const char ff = -1;
    static const char salt[] = "12345678abcdefghijkl"; /* 20 bytes */
    char hs[256];
    int p = 0;
    hs[p++] = 10;                                     /* protocol */
    memcpy(hs + p, "8.0.36-mock", 11); p += 11;
    hs[p++] = '\0';
    hs[p++] = 42; hs[p++] = 0; hs[p++] = 0; hs[p++] = 0;   /* thread id */
    memcpy(hs + p, salt, 8); p += 8;
    hs[p++] = '\0';
    hs[p++] = ff; hs[p++] = ff;       /* capability flags lower */
    hs[p++] = 33;                                     /* charset */
    hs[p++] = 2; hs[p++] = 0;                         /* status */
    hs[p++] = ff; hs[p++] = 0;                /* capability flags upper */
    hs[p++] = 21;                                     /* auth data length */
    memset(hs + p, 0, 10); p += 10;
    memcpy(hs + p, salt + 8, 12); p += 12;
    hs[p++] = '\0';
    memcpy(hs + p, "mysql_native_password", 21); p += 21;
    hs[p++] = '\0';
    mysqlSendPacket(c, 0, hs, p);

    unsigned char seq = 0;
    char buf[4096];
    if (mysqlReadPacket(c, &seq, buf, sizeof(buf)) < 0) return;
    /* Accept the token (OK packet: header, affected, last id, status, warnings). */
    char ok[7] = { 0, 0, 0, 2, 0, 0, 0 };
    mysqlSendPacket(c, (unsigned char)(seq + 1), ok, 7);

    for (;;) {
        int len = mysqlReadPacket(c, &seq, buf, sizeof(buf));
        if (len <= 0) break;
        unsigned char cmd = (unsigned char)buf[0];
        if (cmd == 0x01) break; /* COM_QUIT */
        if (cmd != 0x03) { /* ERR */
            char errp[32] = { ff, 0x28, 0x04, '#', '4', '2', '0', '0', '0', 'x' };
            mysqlSendPacket(c, (unsigned char)(seq + 1), errp, 10);
            continue;
        }
        int isSelect = (len > 4 && (buf[1] == 'S' || buf[1] == 's'));
        if (isSelect) {
            char one[1] = { 1 };
            mysqlSendPacket(c, 1, one, 1);
            /* Column definition: 6 lenenc strings + fixed fields (type LONG). */
            char col[128];
            int q = 0;
            const char* parts[6] = { "def", "appdb", "t", "t", "n", "n" };
            for (int i = 0; i < 6; i++) {
                size_t l = strlen(parts[i]);
                col[q++] = (char)l;
                memcpy(col + q, parts[i], l); q += (int)l;
            }
            col[q++] = 0x0C;
            col[q++] = 33; col[q++] = 0;
            col[q++] = 11; col[q++] = 0; col[q++] = 0; col[q++] = 0;
            col[q++] = 0x03;                           /* LONG */
            col[q++] = 0; col[q++] = 0;                /* flags */
            col[q++] = 0;                              /* decimals */
            col[q++] = 0; col[q++] = 0;                /* filler */
            mysqlSendPacket(c, 2, col, q);
            char eof[5] = { (char)-2, 0, 0, 2, 0 };
            mysqlSendPacket(c, 3, eof, 5);
            mysqlSendPacket(c, 4, "\x02" "42", 3);      /* lenenc "42" */
            mysqlSendPacket(c, 5, eof, 5);
        } else {
            char okp[7] = { 0, 1, 7, 2, 0, 0, 0 };      /* affected=1, last id=7 */
            mysqlSendPacket(c, 1, okp, 7);
        }
    }
}

/* ------------------------------- MongoDB -------------------------------- */
typedef struct { char b[4096]; int n; } MBuf;

static void mbRaw(MBuf* m, const void* d, int n) {
    if (m->n + n > (int)sizeof(m->b)) n = (int)sizeof(m->b) - m->n;
    memcpy(m->b + m->n, d, (size_t)n);
    m->n += n;
}
static void mbByte(MBuf* m, unsigned char v) { mbRaw(m, &v, 1); }
static void mbCStr(MBuf* m, const char* s) { mbRaw(m, s, (int)strlen(s) + 1); }
static void mbI32(MBuf* m, int v) {
    char t[4] = { (char)(v & 0xFF), (char)((v >> 8) & 0xFF), (char)((v >> 16) & 0xFF), (char)((v >> 24) & 0xFF) };
    mbRaw(m, t, 4);
}
static void mbI64(MBuf* m, long long v) {
    char t[8];
    for (int i = 0; i < 8; i++) t[i] = (char)((v >> (8 * i)) & 0xFF);
    mbRaw(m, t, 8);
}
static void mbDouble(MBuf* m, double d) { mbRaw(m, &d, 8); }

static void mbElemStr(MBuf* m, const char* name, const char* val) {
    mbByte(m, 0x02); mbCStr(m, name);
    int len = (int)strlen(val) + 1;
    mbI32(m, len); mbRaw(m, val, len - 1); mbByte(m, 0);
}
static void mbElemInt(MBuf* m, const char* name, int v) { mbByte(m, 0x10); mbCStr(m, name); mbI32(m, v); }
static void mbElemI64(MBuf* m, const char* name, long long v) { mbByte(m, 0x12); mbCStr(m, name); mbI64(m, v); }
static void mbElemDouble(MBuf* m, const char* name, double v) { mbByte(m, 0x01); mbCStr(m, name); mbDouble(m, v); }

/* Wrap accumulated elements into a document (adds length prefix + terminator). */
static void mbDoc(MBuf* out, MBuf* elems) {
    int total = elems->n + 5;
    mbI32(out, total);
    mbRaw(out, elems->b, elems->n);
    mbByte(out, 0);
}
static void mbElemDoc(MBuf* m, const char* name, MBuf* elems) {
    mbByte(m, 0x03); mbCStr(m, name);
    int total = elems->n + 5;
    mbI32(m, total);
    mbRaw(m, elems->b, elems->n);
    mbByte(m, 0);
}
static void mbElemArr(MBuf* m, const char* name, MBuf* elems) {
    mbByte(m, 0x04); mbCStr(m, name);
    int total = elems->n + 5;
    mbI32(m, total);
    mbRaw(m, elems->b, elems->n);
    mbByte(m, 0);
}

static void mongoSendDoc(mock_socket c, int requestId, MBuf* elements) {
    MBuf doc;
    doc.n = 0;
    mbDoc(&doc, elements);
    int total = 16 + 4 + 1 + doc.n;
    char header[16];
    header[0] = (char)(total & 0xFF); header[1] = (char)((total >> 8) & 0xFF);
    header[2] = (char)((total >> 16) & 0xFF); header[3] = (char)((total >> 24) & 0xFF);
    int rid = 1, rto = requestId, op = 2013;
    memcpy(header + 4, &rid, 4);
    memcpy(header + 8, &rto, 4);
    memcpy(header + 12, &op, 4);
    char flags[4] = { 0, 0, 0, 0 };
    char kind = 0;
    send(c, header, 16, 0);
    send(c, flags, 4, 0);
    send(c, &kind, 1, 0);
    send(c, doc.b, doc.n, 0);
}

static int mongoFindCommand(const char* doc, int len, const char* name) {
    char needle[64];
    int nl = snprintf(needle, sizeof(needle), "%s", name);
    for (int i = 0; i + nl + 1 < len; i++) {
        if (memcmp(doc + i, needle, (size_t)nl) == 0 && doc[i + nl] == '\0') return 1;
    }
    return 0;
}

static void mongoServe(mock_socket c) {
    for (;;) {
        char hdr[16];
        if (mockReadExact(c, hdr, 16) < 0) break;
        int len = (unsigned char)hdr[0] | ((unsigned char)hdr[1] << 8) |
                  ((unsigned char)hdr[2] << 16) | ((unsigned char)hdr[3] << 24);
        int requestId = 0;
        memcpy(&requestId, hdr + 4, 4);
        if (len < 21 || len > 65536) break;
        char* body = (char*)malloc((size_t)(len - 16));
        if (!body) break;
        if (mockReadExact(c, body, len - 16) < 0) { free(body); break; }
        const char* doc = body + 5;              /* skip flags + kind */
        int docLen = len - 16 - 5;

        MBuf els;
        els.n = 0;
        mbElemDouble(&els, "ok", 1.0);
        if (mongoFindCommand(doc, docLen, "ping")) {
            /* ok only */
        } else if (mongoFindCommand(doc, docLen, "find")) {
            MBuf first;
            first.n = 0;
            mbElemStr(&first, "name", "alice");
            mbElemInt(&first, "age", 30);
            mbElemStr(&first, "_id", "64f0c0ffee11223344556677");
            MBuf batch;
            batch.n = 0;
            mbElemDoc(&batch, "0", &first);
            MBuf cursor;
            cursor.n = 0;
            mbElemI64(&cursor, "id", 0);
            mbElemStr(&cursor, "ns", "appdb.users");
            mbElemArr(&cursor, "firstBatch", &batch);
            mbElemDoc(&els, "cursor", &cursor);
        } else if (mongoFindCommand(doc, docLen, "listCollections")) {
            MBuf nameDoc;
            nameDoc.n = 0;
            mbElemStr(&nameDoc, "name", "users");
            MBuf batch;
            batch.n = 0;
            mbElemDoc(&batch, "0", &nameDoc);
            MBuf cursor;
            cursor.n = 0;
            mbElemI64(&cursor, "id", 0);
            mbElemStr(&cursor, "ns", "appdb.$cmd");
            mbElemArr(&cursor, "firstBatch", &batch);
            mbElemDoc(&els, "cursor", &cursor);
        } else {
            mbElemInt(&els, "n", 1);
        }
        mongoSendDoc(c, requestId, &els);
        free(body);
    }
}

/* ------------------------------ Cassandra -------------------------------- */
static unsigned int be32(const char* p) {
    return ((unsigned int)(unsigned char)p[0] << 24) | ((unsigned int)(unsigned char)p[1] << 16) |
           ((unsigned int)(unsigned char)p[2] << 8) | (unsigned int)(unsigned char)p[3];
}

static void cqlPutU16(char* p, unsigned int v) { p[0] = (char)((v >> 8) & 0xFF); p[1] = (char)(v & 0xFF); }
static void cqlPutU32(char* p, unsigned int v) {
    p[0] = (char)((v >> 24) & 0xFF); p[1] = (char)((v >> 16) & 0xFF);
    p[2] = (char)((v >> 8) & 0xFF); p[3] = (char)(v & 0xFF);
}

static void cassandraSendFrame(mock_socket c, const char* streamBytes, unsigned char opcode,
                               const char* body, int bodyLen) {
    char hdr[9];
    hdr[0] = (char)-124; /* 0x84: response bit + version 4 */
    hdr[1] = 0;
    hdr[2] = streamBytes[0];
    hdr[3] = streamBytes[1];
    hdr[4] = (char)opcode;
    cqlPutU32(hdr + 5, (unsigned int)bodyLen);
    send(c, hdr, 9, 0);
    if (bodyLen > 0) send(c, body, bodyLen, 0);
}

static void cassandraServe(mock_socket c) {
    for (;;) {
        char hdr[9];
        if (mockReadExact(c, hdr, 9) < 0) break;
        unsigned char opcode = (unsigned char)hdr[4];
        unsigned int len = be32(hdr + 5);
        if (len > 65536) break;
        char* body = (char*)malloc(len ? len : 1);
        if (!body) break;
        if (len > 0 && mockReadExact(c, body, (int)len) < 0) { free(body); break; }

        if (opcode == 0x01) {                    /* STARTUP -> AUTHENTICATE (PLAIN) */
            const char* cls = "org.apache.cassandra.auth.PasswordAuthenticator";
            char authBody[128];
            int ap = 0;
            cqlPutU16(authBody + ap, (unsigned int)strlen(cls)); ap += 2;
            memcpy(authBody + ap, cls, strlen(cls)); ap += (int)strlen(cls);
            cassandraSendFrame(c, hdr + 2, 0x03, authBody, ap);
        } else if (opcode == 0x0F) {             /* AUTH_RESPONSE */
            int ok = 0;
            if (len >= 4) {
                unsigned int tokLen = be32(body);
                if (tokLen == 17 && len >= 4 + 17 &&
                    memcmp(body + 4, "\0cassandra\0secret", 17) == 0) {
                    ok = 1;
                }
            }
            if (ok) {
                char success[4];
                cqlPutU32(success, 0);           /* empty token */
                cassandraSendFrame(c, hdr + 2, 0x10, success, 4);
            } else {
                char err[32];
                cqlPutU32(err, 0x2100);
                cqlPutU16(err + 4, 15);
                memcpy(err + 6, "Bad credentials", 15);
                cassandraSendFrame(c, hdr + 2, 0x00, err, 21);
            }
        } else if (opcode == 0x07) {             /* QUERY */
            unsigned int qlen = be32(body);
            int isSelect = 0;
            if ((int)qlen + 4 <= (int)len) {
                const char* q = body + 4;
                isSelect = (q[0] == 'S' || q[0] == 's') &&
                           (qlen > 6) && (q[1] == 'E' || q[1] == 'e');
            }
            if (isSelect) {
                char res[128];
                int p = 0;
                cqlPutU32(res + p, 2); p += 4;             /* kind: rows */
                cqlPutU32(res + p, 0x0001); p += 4;        /* flags: global spec */
                cqlPutU32(res + p, 1); p += 4;             /* one column */
                cqlPutU16(res + p, 2); p += 2; memcpy(res + p, "ks", 2); p += 2;
                cqlPutU16(res + p, 1); p += 2; memcpy(res + p, "t", 1); p += 1;
                cqlPutU16(res + p, 1); p += 2; memcpy(res + p, "n", 1); p += 1;
                cqlPutU16(res + p, 0x0009); p += 2;        /* int */
                cqlPutU32(res + p, 1); p += 4;             /* one row */
                cqlPutU32(res + p, 4); p += 4;             /* value length */
                cqlPutU32(res + p, 42); p += 4;
                cassandraSendFrame(c, hdr + 2, 0x08, res, p);
            } else {
                char res[4];
                cqlPutU32(res, 1);                          /* kind: void */
                cassandraSendFrame(c, hdr + 2, 0x08, res, 4);
            }
        } else {
            char err[16];
            cqlPutU32(err, 0x000A);
            cqlPutU16(err + 4, 5);
            memcpy(err + 6, "error", 5);
            cassandraSendFrame(c, hdr + 2, 0x00, err, 11);
        }
        free(body);
    }
}

/* -------------------------------- Neo4j ---------------------------------- */
typedef struct { char b[2048]; int n; } NBuf;

static void nbByte(NBuf* b, unsigned char v) { if (b->n < (int)sizeof(b->b)) b->b[b->n++] = (char)v; }
static void nbRaw(NBuf* b, const void* d, int n) {
    if (b->n + n > (int)sizeof(b->b)) n = (int)sizeof(b->b) - b->n;
    memcpy(b->b + b->n, d, (size_t)n);
    b->n += n;
}
static void nbInt(NBuf* b, int v) { nbByte(b, (unsigned char)(v & 0xFF)); }
static void nbStr(NBuf* b, const char* s) {
    int n = (int)strlen(s);
    if (n < 16) nbByte(b, (unsigned char)(0x80 | n));
    else { nbByte(b, 0xD0); nbByte(b, (unsigned char)n); }
    nbRaw(b, s, n);
}
static void nbList1(NBuf* b) { nbByte(b, 0x91); }
static void nbMap(NBuf* b, int count) { nbByte(b, (unsigned char)(0xA0 | count)); }
static void nbStruct(NBuf* b, int fields, unsigned char sig) { nbByte(b, (unsigned char)(0xB0 | fields)); nbByte(b, sig); }

static void neo4jSendMessage(mock_socket c, NBuf* msg) {
    char len[2] = { (char)((msg->n >> 8) & 0xFF), (char)(msg->n & 0xFF) };
    char end[2] = { 0, 0 };
    send(c, len, 2, 0);
    send(c, msg->b, msg->n, 0);
    send(c, end, 2, 0);
}

static void neo4jServe(mock_socket c) {
    char handshake[20];
    if (mockReadExact(c, handshake, 20) < 0) return;
    char chosen[4] = { 0, 0, 4, 4 };
    send(c, chosen, 4, 0);
    for (;;) {
        /* chunked message */
        NBuf msg;
        msg.n = 0;
        for (;;) {
            char hdr[2];
            if (mockReadExact(c, hdr, 2) < 0) return;
            int len = ((unsigned char)hdr[0] << 8) | (unsigned char)hdr[1];
            if (len == 0) break;
            if (msg.n + len > (int)sizeof(msg.b)) return;
            if (mockReadExact(c, msg.b + msg.n, len) < 0) return;
            msg.n += len;
        }
        if (msg.n < 2) return;
        unsigned char sig = (unsigned char)msg.b[1];
        NBuf out;
        out.n = 0;
        if (sig == 0x01) {                    /* HELLO -> SUCCESS {server} */
            nbStruct(&out, 1, 0x70);
            nbMap(&out, 1);
            nbStr(&out, "server"); nbStr(&out, "Neo4j/5.24.0-mock");
        } else if (sig == 0x10) {             /* RUN -> SUCCESS {fields:[n]} */
            nbStruct(&out, 1, 0x70);
            nbMap(&out, 1);
            nbStr(&out, "fields"); nbList1(&out); nbStr(&out, "n");
        } else if (sig == 0x3F) {             /* PULL -> RECORD [42] + SUCCESS */
            nbStruct(&out, 1, 0x71);
            nbList1(&out); nbInt(&out, 42);
            neo4jSendMessage(c, &out);
            out.n = 0;
            nbStruct(&out, 1, 0x70);
            nbMap(&out, 1);
            nbStr(&out, "type"); nbStr(&out, "r");
        } else {
            nbStruct(&out, 0, 0x70);
        }
        neo4jSendMessage(c, &out);
    }
}
