/* WebSocket routing (app.ws) over a real TCP socket and the unified
 * `db` transaction / anti-fake wire contracts.
 *
 * The WebSocket half speaks RFC 6455 by hand on a loopback socket instead of
 * calling the framework in-process, so the assertions cover the real server
 * path: HTTP upgrade, the RFC 6455 accept digest, routed dispatch with :params
 * and query strings, per-message context rebuild, opcode handling, close
 * codes, the legacy echo fallback, and the `app.ws(handler)` catch-all form.
 *
 * The database half drives `with db.transaction(conn)` against the in-process
 * PostgreSQL mock server (BEGIN/COMMIT/ROLLBACK all succeed at the wire level),
 * plus the honest sqlite branch and the anti-fake "simulated" wire results.
 * Nothing here fabricates database data: the mock server only answers with the
 * same rows the real wire client would parse. */

#include "rudy/common.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/object.h"
#include "rudy/web/http_server.h"
#include "test_suites.h"
#include "db_mock_server.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#endif

#ifdef _WIN32
#define WS_TEST_INVALID INVALID_SOCKET
#else
#define WS_TEST_INVALID (-1)
#endif

#define WS_TEST_MAIN_PORT  18091
#define WS_TEST_LEGACY_PORT 18092
#define WS_TEST_ANY_PORT   18093
#define WS_TEST_MAX_PAYLOAD 16384
#define WS_TEST_TIMEOUT_MS 3000

/* RFC 6455 section 1.3 sample key/accept pair. Checking the accept value is a
 * real SHA-1 + base64 assertion: copying whatever the server sent would pass
 * even if the handshake were wrong. */
#define WS_TEST_KEY    "dGhlIHNhbXBsZSBub25jZQ=="
#define WS_TEST_ACCEPT "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="

typedef struct {
    int opcode;
    size_t len;
    unsigned char payload[WS_TEST_MAX_PAYLOAD];
} WsTestFrame;

static void wsTestSleepMs(int ms) {
#ifdef _WIN32
    Sleep((DWORD)ms);
#else
    usleep((unsigned int)(ms * 1000));
#endif
}

static void wsTestCloseSocket(SocketHandle s) {
    if (s == WS_TEST_INVALID) return;
#ifdef _WIN32
    closesocket(s);
#else
    close(s);
#endif
}

static void wsTestSetTimeout(SocketHandle s, int ms) {
#ifdef _WIN32
    DWORD timeoutMs = (DWORD)ms;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeoutMs, (int)sizeof(timeoutMs));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char*)&timeoutMs, (int)sizeof(timeoutMs));
#else
    struct timeval tv;
    tv.tv_sec = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tv, (socklen_t)sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char*)&tv, (socklen_t)sizeof(tv));
#endif
}

static SocketHandle wsTestConnect(int port) {
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((unsigned short)port);
    if (inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) return WS_TEST_INVALID;

#ifdef _WIN32
    SocketHandle s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return WS_TEST_INVALID;
    if (connect(s, (const struct sockaddr*)&addr, (int)sizeof(addr)) != 0) {
        closesocket(s);
        return WS_TEST_INVALID;
    }
#else
    SocketHandle s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return WS_TEST_INVALID;
    if (connect(s, (struct sockaddr*)&addr, (socklen_t)sizeof(addr)) != 0) {
        close(s);
        return WS_TEST_INVALID;
    }
#endif
    wsTestSetTimeout(s, WS_TEST_TIMEOUT_MS);
    return s;
}

static bool wsTestRecvExact(SocketHandle s, void* buf, size_t len) {
    unsigned char* p = (unsigned char*)buf;
    size_t got = 0;
    while (got < len) {
        int n = recv(s, (char*)p + got, (int)(len - got), 0);
        if (n <= 0) return false;
        got += (size_t)n;
    }
    return true;
}

static bool wsTestSendExact(SocketHandle s, const void* buf, size_t len) {
    const unsigned char* p = (const unsigned char*)buf;
    size_t sent = 0;
    while (sent < len) {
        int n = send(s, (const char*)p + sent, (int)(len - sent), 0);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

/* Reads one unmasked server frame. The server never fragments or masks, so a
 * violation is reported as a failed read instead of being papered over. */
static bool wsTestReadFrame(SocketHandle s, WsTestFrame* f) {
    unsigned char head[2];
    if (!wsTestRecvExact(s, head, 2)) return false;
    if ((head[0] & 0x80) == 0) return false; /* fragmented: unsupported here too */
    f->opcode = head[0] & 0x0f;
    if ((head[1] & 0x80) != 0) return false; /* server-to-client frames are unmasked */

    uint64_t len = (uint64_t)(head[1] & 0x7f);
    if (len == 126) {
        unsigned char ext[2];
        if (!wsTestRecvExact(s, ext, 2)) return false;
        len = ((uint64_t)ext[0] << 8) | (uint64_t)ext[1];
    } else if (len == 127) {
        unsigned char ext[8];
        if (!wsTestRecvExact(s, ext, 8)) return false;
        len = 0;
        for (int i = 0; i < 8; i++) len = (len << 8) | (uint64_t)ext[i];
    }
    if (len > (uint64_t)sizeof(f->payload)) return false;
    f->len = (size_t)len;
    if (f->len > 0 && !wsTestRecvExact(s, f->payload, f->len)) return false;
    return true;
}

/* Sends one masked client frame (RFC 6455 requires client-to-server masking). */
static bool wsTestSendFrame(SocketHandle s, int opcode, const unsigned char* payload, size_t len) {
    static const unsigned char mask[4] = {0x37, 0xFA, 0x21, 0x3D};
    unsigned char frame[WS_TEST_MAX_PAYLOAD + 14];
    size_t headerLen;
    if (len > WS_TEST_MAX_PAYLOAD) return false;

    frame[0] = (unsigned char)(0x80 | (opcode & 0x0f)); /* FIN + opcode */
    if (len < 126) {
        frame[1] = (unsigned char)(0x80 | len);
        headerLen = 2;
    } else if (len <= 0xFFFF) {
        frame[1] = (unsigned char)(0x80 | 126);
        frame[2] = (unsigned char)((len >> 8) & 0xffu);
        frame[3] = (unsigned char)(len & 0xffu);
        headerLen = 4;
    } else {
        frame[1] = (unsigned char)(0x80 | 127);
        for (int i = 0; i < 8; i++) frame[2 + i] = (unsigned char)((len >> (56 - 8 * i)) & 0xffu);
        headerLen = 10;
    }
    memcpy(frame + headerLen, mask, 4);
    headerLen += 4;
    for (size_t i = 0; i < len; i++) frame[headerLen + i] = (unsigned char)(payload[i] ^ mask[i & 3u]);
    return wsTestSendExact(s, frame, headerLen + len);
}

static bool wsTestSendText(SocketHandle s, const char* text) {
    return wsTestSendFrame(s, 0x1, (const unsigned char*)text, strlen(text));
}

static bool wsTestSendClose(SocketHandle s, int code) {
    unsigned char payload[2];
    payload[0] = (unsigned char)((code >> 8) & 0xff);
    payload[1] = (unsigned char)(code & 0xff);
    return wsTestSendFrame(s, 0x8, payload, 2);
}

/* Defined below the handshake sender; declared here so the sender can validate
 * the upgrade response it triggers. */
static bool wsTestUpgrade(SocketHandle s, const char* label);

/* Sends a raw RFC 6455 upgrade request for `path` and validates the response.
 * The key is the RFC sample vector, so the accept digest proves the server's
 * SHA-1/base64 path instead of echoing whatever header came back. */
static bool wsTestHandshake(SocketHandle s, const char* path, const char* label) {
    char request[512];
    int n = snprintf(request, sizeof(request),
                     "GET %s HTTP/1.1\r\n"
                     "Host: 127.0.0.1\r\n"
                     "Upgrade: websocket\r\n"
                     "Connection: Upgrade\r\n"
                     "Sec-WebSocket-Key: %s\r\n"
                     "Sec-WebSocket-Version: 13\r\n"
                     "\r\n",
                     path, WS_TEST_KEY);
    if (n <= 0 || (size_t)n >= sizeof(request)) {
        printf("  [FAIL] %s: upgrade request does not fit (%d bytes)\n", label, n);
        return false;
    }
    if (!wsTestSendExact(s, request, (size_t)n)) {
        printf("  [FAIL] %s: could not send the upgrade request\n", label);
        return false;
    }
    return wsTestUpgrade(s, label);
}

/* Reads the upgrade response byte by byte so the follow-up close frame (the
 * unmatched-route case sends one immediately after the handshake) is not
 * swallowed by an over-sized read. */
static bool wsTestUpgrade(SocketHandle s, const char* label) {
    char resp[1024];
    size_t len = 0;
    resp[0] = '\0';
    for (;;) {
        if (len + 1 >= sizeof(resp)) {
            printf("  [FAIL] %s: handshake response exceeds %u bytes\n", label, (unsigned)sizeof(resp));
            return false;
        }
        if (!wsTestRecvExact(s, resp + len, 1)) {
            printf("  [FAIL] %s: connection closed before the handshake completed\n", label);
            return false;
        }
        len++;
        resp[len] = '\0';
        if (len >= 4 && memcmp(resp + len - 4, "\r\n\r\n", 4) == 0) break;
    }

    if (strstr(resp, "HTTP/1.1 101 Switching Protocols") == NULL) {
        printf("  [FAIL] %s: upgrade did not return 101 Switching Protocols\n    response: %s\n",
               label, resp);
        return false;
    }
    const char* accept = strstr(resp, "Sec-WebSocket-Accept: ");
    if (accept == NULL) {
        printf("  [FAIL] %s: no Sec-WebSocket-Accept header\n", label);
        return false;
    }
    accept += strlen("Sec-WebSocket-Accept: ");
    if (strncmp(accept, WS_TEST_ACCEPT, strlen(WS_TEST_ACCEPT)) != 0) {
        printf("  [FAIL] %s: wrong Sec-WebSocket-Accept (RFC 6455 digest mismatch)\n"
               "    expected: %s\n", label, WS_TEST_ACCEPT);
        return false;
    }
    printf("  [OK] %s: 101 Switching Protocols, Sec-WebSocket-Accept=%s\n", label, WS_TEST_ACCEPT);
    return true;
}

static bool wsTestExpectText(SocketHandle s, const char* expected, const char* label) {
    WsTestFrame f;
    if (!wsTestReadFrame(s, &f)) {
        printf("  [FAIL] %s: no server frame arrived\n", label);
        return false;
    }
    if (f.opcode != 0x1) {
        printf("  [FAIL] %s: expected text opcode 0x1, got opcode %d\n", label, f.opcode);
        return false;
    }
    size_t want = strlen(expected);
    if (f.len != want || memcmp(f.payload, expected, want) != 0) {
        printf("  [FAIL] %s: payload mismatch\n    expected: %s\n    actual:   %.*s\n",
               label, expected, (int)f.len, (const char*)f.payload);
        return false;
    }
    printf("  [OK] %s: text frame payload \"%s\"\n", label, expected);
    return true;
}

static bool wsTestExpectBinary(SocketHandle s, const unsigned char* expected, size_t expectedLen,
                               const char* label) {
    WsTestFrame f;
    if (!wsTestReadFrame(s, &f)) {
        printf("  [FAIL] %s: no binary reply arrived\n", label);
        return false;
    }
    if (f.opcode != 0x2) {
        printf("  [FAIL] %s: expected binary opcode 0x2, got opcode %d\n", label, f.opcode);
        return false;
    }
    if (f.len != expectedLen || memcmp(f.payload, expected, expectedLen) != 0) {
        printf("  [FAIL] %s: binary payload mismatch (%u bytes)\n",
               label, (unsigned)f.len);
        return false;
    }
    printf("  [OK] %s: binary opcode 0x2 payload \"%.*s\"\n",
           label, (int)f.len, (const char*)f.payload);
    return true;
}

static bool wsTestExpectPong(SocketHandle s, const unsigned char* payload, size_t payloadLen,
                             const char* label) {
    WsTestFrame f;
    if (!wsTestReadFrame(s, &f)) {
        printf("  [FAIL] %s: no pong arrived\n", label);
        return false;
    }
    if (f.opcode != 0xA) {
        printf("  [FAIL] %s: expected pong opcode 0xA, got opcode %d\n", label, f.opcode);
        return false;
    }
    if (f.len != payloadLen || memcmp(f.payload, payload, payloadLen) != 0) {
        printf("  [FAIL] %s: pong payload does not mirror the ping\n", label);
        return false;
    }
    printf("  [OK] %s: pong opcode 0xA payload \"%.*s\"\n",
           label, (int)f.len, (const char*)f.payload);
    return true;
}

static bool wsTestExpectClose(SocketHandle s, int expectedCode, const char* expectedReason,
                              const char* label) {
    WsTestFrame f;
    if (!wsTestReadFrame(s, &f)) {
        printf("  [FAIL] %s: no close frame arrived\n", label);
        return false;
    }
    if (f.opcode != 0x8) {
        printf("  [FAIL] %s: expected close opcode 0x8, got opcode %d\n", label, f.opcode);
        return false;
    }
    if (f.len < 2) {
        printf("  [FAIL] %s: close frame carries no status code\n", label);
        return false;
    }
    int code = ((int)f.payload[0] << 8) | (int)f.payload[1];
    if (code != expectedCode) {
        printf("  [FAIL] %s: expected close code %d, got %d\n", label, expectedCode, code);
        return false;
    }
    if (expectedReason != NULL && expectedReason[0] != '\0') {
        size_t want = strlen(expectedReason);
        if (f.len - 2 != want || memcmp(f.payload + 2, expectedReason, want) != 0) {
            printf("  [FAIL] %s: close reason mismatch\n    expected: %s\n    actual:   %.*s\n",
                   label, expectedReason, (int)(f.len - 2), (const char*)f.payload + 2);
            return false;
        }
        printf("  [OK] %s: close opcode 0x8 code %d reason \"%s\"\n",
               label, code, expectedReason);
        return true;
    }
    printf("  [OK] %s: close opcode 0x8 code %d\n", label, code);
    return true;
}

/* The server closes the TCP connection right after the close frame; a bounded
 * recv must therefore report EOF (0), not a timeout and not more data. */
static bool wsTestExpectEof(SocketHandle s, const char* label) {
    char byte = 0;
    int n = recv(s, &byte, 1, 0);
    if (n == 0) {
        printf("  [OK] %s: connection ended (EOF)\n", label);
        return true;
    }
    if (n < 0) {
        printf("  [FAIL] %s: the connection stayed open after the close frame\n", label);
        return false;
    }
    printf("  [FAIL] %s: unexpected data after the close frame\n", label);
    return false;
}

/* app.ws('/chat/:room', handler) with a coexisting HTTP GET on the same
 * pattern: routing, :param, query, c.text(), c.send(), per-message context,
 * ping->pong and the client-initiated close handshake. */
static bool wsTestChatScenario(void) {
    bool ok = false;
    SocketHandle s = wsTestConnect(WS_TEST_MAIN_PORT);
    if (s == WS_TEST_INVALID) {
        printf("  [FAIL] chat: could not connect to 127.0.0.1:%d\n", WS_TEST_MAIN_PORT);
        return false;
    }
    if (!wsTestHandshake(s, "/chat/room1?token=abc", "chat")) goto done;
    if (!wsTestSendText(s, "hello-1")) {
        printf("  [FAIL] chat: could not send the first masked text frame\n");
        goto done;
    }
    if (!wsTestExpectText(s, "room=room1 q=abc msg=hello-1", "chat message 1")) goto done;

    /* A second message on the same session must get a context built from the
     * new payload only; a stale context would echo "hello-1" again. */
    if (!wsTestSendText(s, "second-msg")) {
        printf("  [FAIL] chat: could not send the second masked text frame\n");
        goto done;
    }
    if (!wsTestExpectText(s, "room=room1 q=abc msg=second-msg", "chat message 2 (fresh context)")) goto done;

    {
        static const unsigned char pingPayload[] = {'h', 'b', '-', '1'};
        if (!wsTestSendFrame(s, 0x9, pingPayload, sizeof(pingPayload))) {
            printf("  [FAIL] chat: could not send the ping frame\n");
            goto done;
        }
        if (!wsTestExpectPong(s, pingPayload, sizeof(pingPayload), "chat ping->pong")) goto done;
    }

    if (!wsTestSendClose(s, 1000)) {
        printf("  [FAIL] chat: could not send the close frame\n");
        goto done;
    }
    if (!wsTestExpectClose(s, 1000, NULL, "chat client close")) goto done;
    if (!wsTestExpectEof(s, "chat connection end")) goto done;
    ok = true;
done:
    wsTestCloseSocket(s);
    return ok;
}

/* An unmatched ws path is still upgraded (the browser sees a normal handshake)
 * and then closed with 1008 instead of falling through to the legacy echo. */
static bool wsTestUnmatchedScenario(void) {
    bool ok = false;
    SocketHandle s = wsTestConnect(WS_TEST_MAIN_PORT);
    if (s == WS_TEST_INVALID) {
        printf("  [FAIL] unmatched: could not connect to 127.0.0.1:%d\n", WS_TEST_MAIN_PORT);
        return false;
    }
    if (!wsTestHandshake(s, "/nope", "unmatched path")) goto done;
    if (!wsTestExpectClose(s, 1008, NULL, "unmatched path")) goto done;
    if (!wsTestExpectEof(s, "unmatched path connection end")) goto done;
    ok = true;
done:
    wsTestCloseSocket(s);
    return ok;
}

/* Binary route: c.opcode()/c.binary() see opcode 2 and c.send_binary() emits an
 * opcode-2 reply (not a text frame). */
static bool wsTestBinaryScenario(void) {
    bool ok = false;
    static const unsigned char request[] = {'R', 'U', 'D', 'Y'};
    static const unsigned char reply[] = {'B', 'I', 'N', '-', 'O', 'K'};
    SocketHandle s = wsTestConnect(WS_TEST_MAIN_PORT);
    if (s == WS_TEST_INVALID) {
        printf("  [FAIL] binary: could not connect to 127.0.0.1:%d\n", WS_TEST_MAIN_PORT);
        return false;
    }
    if (!wsTestHandshake(s, "/bin", "binary")) goto done;
    if (!wsTestSendFrame(s, 0x2, request, sizeof(request))) {
        printf("  [FAIL] binary: could not send the masked binary frame\n");
        goto done;
    }
    if (!wsTestExpectBinary(s, reply, sizeof(reply), "binary reply")) goto done;
    if (!wsTestSendClose(s, 1000)) goto done;
    if (!wsTestExpectClose(s, 1000, NULL, "binary client close")) goto done;
    if (!wsTestExpectEof(s, "binary connection end")) goto done;
    ok = true;
done:
    wsTestCloseSocket(s);
    return ok;
}

/* c.close(1000, "done") ends the session with that exact close frame. */
static bool wsTestHandlerCloseScenario(void) {
    bool ok = false;
    SocketHandle s = wsTestConnect(WS_TEST_MAIN_PORT);
    if (s == WS_TEST_INVALID) {
        printf("  [FAIL] handler close: could not connect to 127.0.0.1:%d\n", WS_TEST_MAIN_PORT);
        return false;
    }
    if (!wsTestHandshake(s, "/close", "handler close")) goto done;
    if (!wsTestSendText(s, "shutdown")) {
        printf("  [FAIL] handler close: could not send the text frame\n");
        goto done;
    }
    if (!wsTestExpectClose(s, 1000, "done", "handler c.close(1000, \"done\")")) goto done;
    if (!wsTestExpectEof(s, "handler close connection end")) goto done;
    ok = true;
done:
    wsTestCloseSocket(s);
    return ok;
}

/* A handler that just returns a string sends exactly one text frame with it. */
static bool wsTestReturnStringScenario(void) {
    bool ok = false;
    SocketHandle s = wsTestConnect(WS_TEST_MAIN_PORT);
    if (s == WS_TEST_INVALID) {
        printf("  [FAIL] return string: could not connect to 127.0.0.1:%d\n", WS_TEST_MAIN_PORT);
        return false;
    }
    if (!wsTestHandshake(s, "/echo", "return string")) goto done;
    if (!wsTestSendText(s, "plain-str")) goto done;
    if (!wsTestExpectText(s, "plain:plain-str", "handler return string")) goto done;
    /* The handler returns a value, not c.send(): no second frame may appear. */
    {
        WsTestFrame extra;
        wsTestSetTimeout(s, 250);
        if (wsTestReadFrame(s, &extra)) {
            printf("  [FAIL] return string: an extra frame was sent after the returned string\n");
            goto done;
        }
        wsTestSetTimeout(s, WS_TEST_TIMEOUT_MS);
    }
    if (!wsTestSendClose(s, 1000)) goto done;
    if (!wsTestExpectClose(s, 1000, NULL, "return string client close")) goto done;
    if (!wsTestExpectEof(s, "return string connection end")) goto done;
    ok = true;
done:
    wsTestCloseSocket(s);
    return ok;
}

/* HTTP GET on the same pattern proves app.ws routes never enter the HTTP route
 * table and that the ws dispatcher did not consume plain requests. */
static bool wsTestHttpCoexistenceScenario(void) {
    bool ok = false;
    SocketHandle s = wsTestConnect(WS_TEST_MAIN_PORT);
    if (s == WS_TEST_INVALID) {
        printf("  [FAIL] http coexistence: could not connect to 127.0.0.1:%d\n", WS_TEST_MAIN_PORT);
        return false;
    }
    {
        static const char request[] =
            "GET /chat/room1?token=abc HTTP/1.1\r\n"
            "Host: 127.0.0.1:18091\r\n"
            "Connection: close\r\n\r\n";
        char response[4096];
        size_t total = 0;
        response[0] = '\0';
        if (!wsTestSendExact(s, request, strlen(request))) {
            printf("  [FAIL] http coexistence: could not send the HTTP request\n");
            goto done;
        }
        while (total + 1 < sizeof(response)) {
            int n = recv(s, response + total, (int)(sizeof(response) - 1 - total), 0);
            if (n <= 0) break;
            total += (size_t)n;
            response[total] = '\0';
        }
        if (strstr(response, "200 OK") == NULL) {
            printf("  [FAIL] http coexistence: GET /chat/room1 did not return 200 OK\n"
                   "    response: %s\n", response);
            goto done;
        }
        if (strstr(response, "http-room=room1") == NULL) {
            printf("  [FAIL] http coexistence: HTTP handler did not run for /chat/:room\n"
                   "    response: %s\n", response);
            goto done;
        }
        printf("  [OK] http coexistence: GET /chat/room1 -> 200 OK, body has http-room=room1\n");
    }
    ok = true;
done:
    wsTestCloseSocket(s);
    return ok;
}

/* An app without any app.ws() routes keeps the legacy protocol echo: upgrade
 * succeeds and text frames are mirrored. */
static bool wsTestLegacyEchoScenario(void) {
    bool ok = false;
    SocketHandle s = wsTestConnect(WS_TEST_LEGACY_PORT);
    if (s == WS_TEST_INVALID) {
        printf("  [FAIL] legacy echo: could not connect to 127.0.0.1:%d\n", WS_TEST_LEGACY_PORT);
        return false;
    }
    if (!wsTestHandshake(s, "/legacy/path", "legacy echo")) goto done;
    if (!wsTestSendText(s, "legacy-echo")) goto done;
    if (!wsTestExpectText(s, "legacy-echo", "legacy protocol echo")) goto done;
    if (!wsTestSendClose(s, 1000)) goto done;
    if (!wsTestExpectClose(s, 1000, NULL, "legacy echo client close")) goto done;
    if (!wsTestExpectEof(s, "legacy echo connection end")) goto done;
    ok = true;
done:
    wsTestCloseSocket(s);
    return ok;
}

/* app.ws(handler) is documented as app.ws(catch-all-pattern, handler); a routed
 * handler (prefix "any:") proves the route matched, while the legacy echo would
 * have mirrored the bare payload. */
static bool wsTestCatchAllScenario(void) {
    bool ok = false;
    SocketHandle s = wsTestConnect(WS_TEST_ANY_PORT);
    if (s == WS_TEST_INVALID) {
        printf("  [FAIL] one-arg ws: could not connect to 127.0.0.1:%d\n", WS_TEST_ANY_PORT);
        return false;
    }
    if (!wsTestHandshake(s, "/deep/nested", "one-arg ws")) goto done;
    if (!wsTestSendText(s, "one-arg")) goto done;
    if (!wsTestExpectText(s, "any:one-arg", "app.ws(handler) catch-all route")) goto done;
    if (!wsTestSendClose(s, 1000)) goto done;
    if (!wsTestExpectClose(s, 1000, NULL, "one-arg ws client close")) goto done;
    if (!wsTestExpectEof(s, "one-arg ws connection end")) goto done;
    ok = true;
done:
    wsTestCloseSocket(s);
    return ok;
}

static bool wsTestGetAppValue(const char* name, Value* out) {
    Value v;
    if (!tableGet(&vm.globals, copyString(name, (int)strlen(name)), &v) || !IS_DICT(v)) {
        printf("  [FAIL] Rudy script did not define the WebApp '%s'\n", name);
        return false;
    }
    *out = v;
    return true;
}

static bool wsTestStartServer(int port, Value app) {
    if (!startHttpServerBackground(port, app)) {
        printf("  [FAIL] startHttpServerBackground(%d) failed\n", port);
        return false;
    }
    /* The listener is up when startHttpServerBackground returns; give worker
     * pool threads a moment to settle exactly like testHttpServerSubsystem. */
    wsTestSleepMs(30);
    return true;
}

static bool wsTestRunWebSocketSection(void) {
    const char* code =
        "import web\n"
        "\n"
        "def ws_chat(c):\n"
        "    c.send('room=' + c.param('room') + ' q=' + str(c.query('token')) + ' msg=' + c.text())\n"
        "\n"
        "def ws_bin(c):\n"
        "    if c.opcode() == 2 and c.binary() == 'RUDY':\n"
        "        c.send_binary('BIN-OK')\n"
        "\n"
        "def ws_close(c):\n"
        "    c.close(1000, 'done')\n"
        "\n"
        "def ws_echo(c):\n"
        "    return 'plain:' + c.text()\n"
        "\n"
        "def http_chat(c):\n"
        "    return 'http-room=' + c.param('room')\n"
        "\n"
        "app1 = web.App()\n"
        "app1.get('/chat/:room', http_chat)\n"
        "app1.ws('/chat/:room', ws_chat)\n"
        "app1.ws('/bin', ws_bin)\n"
        "app1.ws('/close', ws_close)\n"
        "app1.ws('/echo', ws_echo)\n"
        "\n"
        "app2 = web.App()\n"
        "app2.get('/legacy', http_chat)\n"
        "\n"
        "app3 = web.App()\n"
        "def ws_any(c):\n"
        "    c.send('any:' + c.text())\n"
        "app3.ws(ws_any)\n"
        "\n"
        "if len(app1['ws_routes']) != 4:\n"
        "    raise RuntimeError('app1 must register exactly 4 WebSocket routes')\n"
        "if 'ws_routes' in app2:\n"
        "    raise RuntimeError('app2 must not register any WebSocket route')\n"
        "print('WS apps ready')\n";

    bool ok = true;
    Value app1, app2, app3;
    initVM();
    if (interpret(code) != INTERPRET_OK) {
        printf("  [FAIL] building the WebSocket Rudy apps failed\n");
        freeVM();
        return false;
    }
    if (!wsTestGetAppValue("app1", &app1) ||
        !wsTestGetAppValue("app2", &app2) ||
        !wsTestGetAppValue("app3", &app3)) {
        freeVM();
        return false;
    }

    /* app.ws routes: routing/params/query/opcodes/close codes. */
    if (wsTestStartServer(WS_TEST_MAIN_PORT, app1)) {
        ok = wsTestChatScenario() && ok;
        ok = wsTestUnmatchedScenario() && ok;
        ok = wsTestBinaryScenario() && ok;
        ok = wsTestHandlerCloseScenario() && ok;
        ok = wsTestReturnStringScenario() && ok;
        ok = wsTestHttpCoexistenceScenario() && ok;
        stopHttpServer();
    } else {
        ok = false;
    }

    /* No app.ws routes: legacy echo fallback. */
    if (wsTestStartServer(WS_TEST_LEGACY_PORT, app2)) {
        ok = wsTestLegacyEchoScenario() && ok;
        stopHttpServer();
    } else {
        ok = false;
    }

    /* app.ws(handler) one-argument form. */
    if (wsTestStartServer(WS_TEST_ANY_PORT, app3)) {
        ok = wsTestCatchAllScenario() && ok;
        stopHttpServer();
    } else {
        ok = false;
    }

    stopHttpServer(); /* idempotent: belt-and-braces if a start path bailed out */
    freeVM();
    return ok;
}

/* db.transaction() / anti-fake wire contract script. The PostgreSQL mock port
 * is injected: it answers every non-SELECT statement with CommandComplete "OK",
 * so BEGIN/COMMIT/ROLLBACK succeed at the wire level and the wrapper state
 * machine is exercised through the real client. */
static void dbTestBuildSuiteCode(char* out, size_t outCap, int pgPort) {
    const char* fmt =
        "import db\n"
        "import postgres\n"
        "import mysql\n"
        "import sqlite3\n"
        "\n"
        "def ensure(cond, msg):\n"
        "    if not cond:\n"
        "        raise RuntimeError('CHECK-FAIL: ' + msg)\n"
        "\n"
        "# --- anti-fake wire results: a simulated connection never fabricates data ---\n"
        "sim_pg = postgres.connect('postgresql://localhost:5432/nope', 50)\n"
        "ensure(sim_pg['simulated'] == True, 'simulated postgres connect must set simulated=True')\n"
        "ensure(sim_pg.get('connect_error') != None, 'simulated postgres connect must expose connect_error')\n"
        "ensure(len(str(sim_pg.get('connect_error'))) > 0, 'connect_error must be non-empty')\n"
        "pg_res = sim_pg.execute('SELECT 1')\n"
        "ensure(pg_res['status'] == 'simulated', 'simulated postgres execute status must be simulated')\n"
        "ensure(pg_res['status'] != 'success', 'simulated postgres execute must never claim success')\n"
        "ensure(pg_res['simulated'] == True, 'simulated postgres execute must set simulated=True')\n"
        "ensure(pg_res['executed'] == False, 'simulated postgres execute must set executed=False')\n"
        "ensure(len(pg_res['rows']) == 0, 'simulated postgres execute must not invent rows')\n"
        "ensure(len(pg_res['columns']) == 0, 'simulated postgres execute must not invent columns')\n"
        "ensure(pg_res['row_count'] == 0, 'simulated postgres row_count must be 0')\n"
        "ensure(pg_res['affected_rows'] == 0, 'simulated postgres affected_rows must be 0')\n"
        "ensure(pg_res['command'] == 'SIMULATED', 'simulated postgres command must be SIMULATED')\n"
        "ensure(len(pg_res['error']) > 0, 'simulated postgres execute must carry an error string')\n"
        "ensure('NOT executed' in pg_res['error'], 'simulated postgres error must say it was NOT executed')\n"
        "ensure(pg_res.get('connect_error') != None, 'simulated postgres result must carry connect_error')\n"
        "print('anti-fake pg:', pg_res['status'], 'executed=', pg_res['executed'], 'rows=', len(pg_res['rows']), 'NOT-executed-error=', 'NOT executed' in pg_res['error'])\n"
        "pg_tables_raised = False\n"
        "try:\n"
        "    sim_pg.tables()\n"
        "except Exception as e:\n"
        "    pg_tables_raised = True\n"
        "    pg_err = str(e)\n"
        "    ensure('simulated' in pg_err, 'postgres.tables() error must state the connection is simulated')\n"
        "    ensure('nothing was queried' in pg_err, 'postgres.tables() error must say nothing was queried')\n"
        "ensure(pg_tables_raised, 'postgres.tables() must raise instead of inventing a schema')\n"
        "pg_fetch_raised = False\n"
        "try:\n"
        "    sim_pg.fetch_all()\n"
        "except Exception as e:\n"
        "    pg_fetch_raised = True\n"
        "    pg_fetch_err = str(e)\n"
        "    ensure('simulated' in pg_fetch_err, 'postgres.fetch_all() error must state simulated')\n"
        "    ensure('nothing was queried' in pg_fetch_err, 'postgres.fetch_all() error must say nothing was queried')\n"
        "ensure(pg_fetch_raised, 'postgres.fetch_all() must raise on a simulated connection')\n"
        "\n"
        "sim_my = mysql.connect('mysql://localhost:3306/nope', 50)\n"
        "ensure(sim_my['simulated'] == True, 'simulated mysql connect must set simulated=True')\n"
        "ensure(sim_my.get('connect_error') != None, 'simulated mysql connect must expose connect_error')\n"
        "my_res = sim_my.query('SELECT 1')\n"
        "ensure(my_res['status'] == 'simulated', 'simulated mysql query status must be simulated')\n"
        "ensure(my_res['status'] != 'success', 'simulated mysql query must never claim success')\n"
        "ensure(my_res['executed'] == False, 'simulated mysql query must set executed=False')\n"
        "ensure(len(my_res['rows']) == 0 and len(my_res['columns']) == 0, 'simulated mysql must not invent rows/columns')\n"
        "ensure(my_res['row_count'] == 0 and my_res['affected_rows'] == 0, 'simulated mysql counts must be 0')\n"
        "ensure('NOT executed' in my_res['error'], 'simulated mysql error must say it was NOT executed')\n"
        "my_exec = sim_my.execute('INSERT INTO t VALUES (1)')\n"
        "ensure(my_exec['status'] == 'simulated' and my_exec['executed'] == False, 'simulated mysql execute must not report execution')\n"
        "ensure(my_exec['affected_rows'] == 0, 'simulated mysql execute must not report affected rows')\n"
        "print('anti-fake mysql:', my_res['status'], 'executed=', my_res['executed'], 'rows=', len(my_res['rows']), 'affected_rows=', my_exec['affected_rows'])\n"
        "my_tables_raised = False\n"
        "try:\n"
        "    sim_my.show_tables()\n"
        "except Exception as e:\n"
        "    my_tables_raised = True\n"
        "    my_err = str(e)\n"
        "    ensure('simulated' in my_err, 'mysql.show_tables() error must state simulated')\n"
        "    ensure('nothing was queried' in my_err, 'mysql.show_tables() error must say nothing was queried')\n"
        "ensure(my_tables_raised, 'mysql.show_tables() must raise on a simulated connection')\n"
        "\n"
        "# --- with db.transaction(conn): live mock PostgreSQL ---\n"
        "conn = postgres.connect('postgresql://tester@127.0.0.1:%d/appdb', 2000)\n"
        "ensure(conn['simulated'] == False, 'mock postgres connection must be live')\n"
        "\n"
        "tx = None\n"
        "with db.transaction(conn) as tx_live:\n"
        "    tx = tx_live\n"
        "    ensure(tx['active'] == True, 'normal exit: wrapper must be active inside the block')\n"
        "    ensure(tx.in_transaction() == True, 'normal exit: tx.in_transaction() must be True inside')\n"
        "    ensure(db.in_transaction(conn) == True, 'normal exit: db.in_transaction(conn) must be True inside')\n"
        "    ensure(conn['_tx_depth'] == 1, 'normal exit: a successful BEGIN must set _tx_depth to 1')\n"
        "ensure(tx['active'] == False, 'normal exit: wrapper must be inactive after the block')\n"
        "ensure(tx['committed'] == True, 'normal exit: wrapper must report committed')\n"
        "ensure(tx['rolled_back'] == False, 'normal exit: wrapper must not report rolled back')\n"
        "ensure(tx.in_transaction() == False, 'normal exit: tx.in_transaction() must be False after commit')\n"
        "ensure(conn['_tx_depth'] == 0, 'normal exit: _tx_depth must return to 0')\n"
        "print('db.transaction normal exit: committed=', tx['committed'], 'rolled_back=', tx['rolled_back'], 'active=', tx['active'], '_tx_depth=', conn['_tx_depth'])\n"
        "\n"
        "tx_err = None\n"
        "body_raised = False\n"
        "try:\n"
        "    with db.transaction(conn) as tx_err_live:\n"
        "        tx_err = tx_err_live\n"
        "        ensure(tx_err['active'] == True, 'exception body: wrapper must be active')\n"
        "        raise ValueError('boom')\n"
        "except ValueError as e:\n"
        "    body_raised = True\n"
        "    ensure(str(e) == 'boom', 'exception body: the original exception must propagate unchanged')\n"
        "ensure(body_raised, 'exception body: the exception must reach the caller')\n"
        "ensure(tx_err['active'] == False, 'exception body: wrapper must be inactive afterwards')\n"
        "ensure(tx_err['rolled_back'] == True, 'exception body: wrapper must report rolled back')\n"
        "ensure(tx_err['committed'] == False, 'exception body: wrapper must not report committed')\n"
        "ensure(conn['_tx_depth'] == 0, 'exception body: _tx_depth must return to 0')\n"
        "print('db.transaction body exception: rolled_back=', tx_err['rolled_back'], 'committed=', tx_err['committed'], '_tx_depth=', conn['_tx_depth'], 'propagated=', body_raised)\n"
        "\n"
        "tx_early = None\n"
        "with db.transaction(conn) as tx_early_live:\n"
        "    tx_early = tx_early_live\n"
        "    tx_early.commit()\n"
        "    ensure(tx_early['active'] == False, 'early commit: commit() must end the transaction')\n"
        "ensure(tx_early['committed'] == True, 'early commit: wrapper must report committed')\n"
        "ensure(conn['_tx_depth'] == 0, 'early commit: __exit__ must be a no-op after commit()')\n"
        "second_commit_raised = False\n"
        "try:\n"
        "    tx_early.commit()\n"
        "except Exception as e:\n"
        "    second_commit_raised = True\n"
        "    ensure('not active' in str(e), 'second commit must explain the transaction is not active')\n"
        "ensure(second_commit_raised, 'a second tx.commit() must raise instead of pretending')\n"
        "\n"
        "tx_rb = None\n"
        "with db.transaction(conn) as tx_rb_live:\n"
        "    tx_rb = tx_rb_live\n"
        "    tx_rb.rollback()\n"
        "    ensure(tx_rb['active'] == False, 'early rollback: rollback() must end the transaction')\n"
        "ensure(tx_rb['rolled_back'] == True, 'early rollback: wrapper must report rolled back')\n"
        "ensure(tx_rb['committed'] == False, 'early rollback: wrapper must not report committed')\n"
        "ensure(conn['_tx_depth'] == 0, 'early rollback: __exit__ must be a no-op after rollback()')\n"
        "second_rollback_raised = False\n"
        "try:\n"
        "    tx_rb.rollback()\n"
        "except Exception as e:\n"
        "    second_rollback_raised = True\n"
        "    ensure('not active' in str(e), 'second rollback must explain the transaction is not active')\n"
        "ensure(second_rollback_raised, 'a second tx.rollback() must raise instead of pretending')\n"
        "print('early commit + early rollback end the transaction; second commit/rollback calls raise')\n"
        "\n"
        "outer = None\n"
        "with db.transaction(conn) as outer_live:\n"
        "    outer = outer_live\n"
        "    nested_rejected = False\n"
        "    try:\n"
        "        with db.transaction(conn) as inner:\n"
        "            ensure(False, 'nested transaction body must never run')\n"
        "    except Exception as e:\n"
        "        nested_rejected = True\n"
        "        nested_msg = str(e)\n"
        "        ensure('already in a transaction' in nested_msg, 'nested rejection must explain the active transaction')\n"
        "        ensure('nested' in nested_msg, 'nested rejection must say nesting is rejected')\n"
        "    ensure(nested_rejected, 'nested with db.transaction() must raise')\n"
        "    ensure(outer['active'] == True, 'nested rejection must not disturb the outer transaction')\n"
        "ensure(outer['committed'] == True, 'the outer transaction must still commit')\n"
        "ensure(conn['_tx_depth'] == 0, 'outer commit must reset _tx_depth')\n"
        "print('nested with db.transaction() rejected; outer committed=', outer['committed'], '_tx_depth=', conn['_tx_depth'])\n"
        "\n"
        "bad_conn_raised = False\n"
        "try:\n"
        "    db.transaction(123)\n"
        "except Exception as e:\n"
        "    bad_conn_raised = True\n"
        "    ensure(len(str(e)) > 0, 'db.transaction(123) must explain the rejected argument')\n"
        "ensure(bad_conn_raised, 'db.transaction(123) must reject a non-connection')\n"
        "no_arg_raised = False\n"
        "try:\n"
        "    db.transaction()\n"
        "except Exception:\n"
        "    no_arg_raised = True\n"
        "ensure(no_arg_raised, 'db.transaction() without a connection must raise')\n"
        "\n"
        "sim_conn_tx = db.transaction(sim_pg)\n"
        "sim_body_ran = False\n"
        "sim_tx_error = ''\n"
        "try:\n"
        "    with sim_conn_tx:\n"
        "        sim_body_ran = True\n"
        "except Exception as e:\n"
        "    sim_tx_error = str(e)\n"
        "ensure(sim_body_ran == False, 'simulated connection: the transaction body must not run')\n"
        "ensure('simulated' in sim_tx_error, 'simulated connection: failure must say the connection is simulated')\n"
        "ensure(sim_conn_tx['active'] == False, 'simulated connection: wrapper must stay inactive')\n"
        "ensure(sim_conn_tx['committed'] == False, 'simulated connection: nothing may be reported as committed')\n"
        "ensure(sim_conn_tx['rolled_back'] == False, 'simulated connection: no rollback may be claimed either')\n"
        "ensure(db.in_transaction(sim_pg) == False, 'simulated connection: no transaction was started')\n"
        "print('simulated conn transaction refused honestly: body_ran=', sim_body_ran, 'committed=', sim_conn_tx['committed'])\n"
        "conn.close()\n"
        "\n"
        "# --- sqlite branch: honest about the engine that is actually active ---\n"
        "engine = sqlite3.engine()\n"
        "print('sqlite engine:', engine)\n"
        "ensure(engine in ('native', 'simulation'), 'sqlite3.engine() must report a known engine')\n"
        "sq = sqlite3.connect(':memory:')\n"
        "if engine == 'native':\n"
        "    sq.execute('CREATE TABLE t (a INTEGER)')\n"
        "    stx = None\n"
        "    with db.transaction(sq) as stx_live:\n"
        "        stx = stx_live\n"
        "        ensure(stx['active'] == True, 'sqlite native: wrapper must be active inside')\n"
        "        ensure(db.in_transaction(sq) == True, 'sqlite native: db.in_transaction() must be True inside')\n"
        "        sq.execute('INSERT INTO t (a) VALUES (1)')\n"
        "    ensure(stx['committed'] == True, 'sqlite native: normal exit must commit')\n"
        "    ensure(db.in_transaction(sq) == False, 'sqlite native: transaction must end')\n"
        "    ensure(len(sq.query('SELECT * FROM t')) == 1, 'sqlite native: the committed row must persist')\n"
        "    stx_rb = None\n"
        "    try:\n"
        "        with db.transaction(sq) as stx_rb_live:\n"
        "            stx_rb = stx_rb_live\n"
        "            sq.execute('INSERT INTO t (a) VALUES (2)')\n"
        "            raise ValueError('sqlite-rollback')\n"
        "    except ValueError:\n"
        "        pass\n"
        "    ensure(stx_rb['rolled_back'] == True, 'sqlite native: a body exception must roll back')\n"
        "    ensure(len(sq.query('SELECT * FROM t')) == 1, 'sqlite native: rollback must drop the row')\n"
        "    print('sqlite native: committed=', stx['committed'], 'rolled_back=', stx_rb['rolled_back'], 'rows_after_rollback=', len(sq.query('SELECT * FROM t')))\n"
        "else:\n"
        "    sim_sqlite_tx = db.transaction(sq)\n"
        "    sim_sqlite_ran = False\n"
        "    sim_sqlite_error = ''\n"
        "    try:\n"
        "        with sim_sqlite_tx:\n"
        "            sim_sqlite_ran = True\n"
        "    except Exception as e:\n"
        "        sim_sqlite_error = str(e)\n"
        "    ensure(sim_sqlite_ran == False, 'simulated sqlite: the transaction body must not run')\n"
        "    ensure('has no transactions' in sim_sqlite_error, 'simulated sqlite must say it has no transactions')\n"
        "    ensure('never faked' in sim_sqlite_error, 'simulated sqlite must say commit/rollback are never faked')\n"
        "    ensure(sim_sqlite_tx['committed'] == False, 'simulated sqlite must not report a commit')\n"
        "    print('sqlite simulation: transaction refused honestly (has-no-transactions=', 'has no transactions' in sim_sqlite_error, ')')\n"
        "sq.close()\n"
        "\n"
        "# --- guard against over-correcting: a live mock connection still works ---\n"
        "live = postgres.connect('postgresql://tester@127.0.0.1:%d/appdb', 2000)\n"
        "ensure(live['simulated'] == False, 'live mock postgres must not be simulated')\n"
        "live_res = live.execute('SELECT 1')\n"
        "ensure(live_res['status'] == 'success', 'live mock postgres must still return status success')\n"
        "ensure(live_res['row_count'] == 1, 'live mock postgres must return one row')\n"
        "ensure(len(live_res['rows']) == 1 and live_res['rows'][0]['n'] == 42, 'live mock postgres must return the real row value')\n"
        "ensure(len(live_res['columns']) == 1 and live_res['columns'][0] == 'n', 'live mock postgres must return the real column name')\n"
        "print('live mock postgres: status=', live_res['status'], 'row_count=', live_res['row_count'], 'n=', live_res['rows'][0]['n'])\n"
        "live.close()\n"
        "print('db.transaction + anti-fake wire checks OK')\n";

    int n = snprintf(out, outCap, fmt, pgPort, pgPort);
    if (n < 0 || (size_t)n >= outCap) {
        printf("  [FAIL] database suite script was truncated (%d bytes)\n", n);
        exit(1);
    }
}

static bool dbTestRunSection(void) {
    int pgPort = dbMockStartPostgres();
    if (pgPort <= 0) {
        printf("  [FAIL] dbMockStartPostgres() could not start the in-process PostgreSQL mock\n");
        return false;
    }

    static char code[65536];
    dbTestBuildSuiteCode(code, sizeof(code), pgPort);

    initVM();
    InterpretResult r = interpret(code);
    freeVM();
    /* Deliberately no dbMockStopAll() here: its g_stop flag is process-global
     * and one-way, so stopping the mock would silently kill the later
     * testDatabaseSuite servers in a full rudy_test run. The listener/thread
     * are reclaimed when the test process exits (and freeVM() above already
     * closed the wire sockets). */

    if (r != INTERPRET_OK) {
        printf("  [FAIL] db.transaction/anti-fake suite failed (interpret status %d)\n", (int)r);
        return false;
    }
    return true;
}

void testWebSocketRoutingAndDbTransactionSuite(void) {
    printf("Running WebSocket app.ws routing + db.transaction/anti-fake wire suite...\n");

    bool ok = wsTestRunWebSocketSection();
    if (ok) {
        ok = dbTestRunSection();
    } else {
        printf("  [SKIP] database section not run: the WebSocket section already failed\n");
    }

    if (!ok) {
        printf("WebSocket/DB transaction suite FAILED\n");
        exit(1);
    }
    printf("Passed!\n\n");
}
