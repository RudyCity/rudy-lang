/* test_socket_windows.c
 * Windows-specific socket regression tests (Winsock2).
 * Compiled only when _WIN32 is defined (gated by CMake).
 *
 * Verifies:
 *  - WSAStartup / WSACleanup pair works
 *  - socket(AF_INET, SOCK_STREAM) returns a valid handle
 *  - getaddrinfo("localhost", ...) returns a non-NULL result
 *  - getaddrinfo() on a bogus host returns a non-zero error code
 *
 * These tests do not connect to a live server; they only exercise the
 * Winsock API surface that builtin.c relies on for the http / socket stdlib.
 */
#include "rudy/common.h"

#include <stdio.h>
#include <string.h>
#include <winsock2.h>
#include <ws2tcpip.h>

static int failures = 0;
#define ASSERT(cond, msg)                                                          \
    do {                                                                            \
        if (!(cond)) {                                                              \
            printf("  [FAIL] %s (line %d): %s\n", __func__, __LINE__, msg);         \
            failures++;                                                             \
        } else {                                                                    \
            printf("  [ok]   %s\n", msg);                                           \
        }                                                                           \
    } while (0)

static void testWinsockInit(void) {
    WSADATA wsa;
    int rc = WSAStartup(MAKEWORD(2, 2), &wsa);
    ASSERT(rc == 0, "WSAStartup(2,2) succeeds");
    if (rc == 0) WSACleanup();
}

static void testSocketAndAddrinfo(void) {
    WSADATA wsadata;
    ASSERT(WSAStartup(MAKEWORD(2, 2), &wsadata) == 0, "WSAStartup for loopback test");

    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    ASSERT(s != INVALID_SOCKET, "socket(AF_INET, SOCK_STREAM) returns valid handle");

    struct addrinfo hints;
    struct addrinfo* res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    int rc = getaddrinfo("localhost", NULL, &hints, &res);
    ASSERT(rc == 0 && res != NULL, "getaddrinfo(\"localhost\") returns a result");
    if (res) freeaddrinfo(res);

    closesocket(s);
    WSACleanup();
}

static void testInvalidHost(void) {
    WSADATA wsadata;
    if (WSAStartup(MAKEWORD(2, 2), &wsadata) != 0) return;

    struct addrinfo hints;
    struct addrinfo* res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    int rc = getaddrinfo("this.host.should.never.resolve.invalid", NULL, &hints, &res);
    ASSERT(rc != 0, "getaddrinfo of bogus host returns a non-zero error code");
    if (res) freeaddrinfo(res);

    WSACleanup();
}

int main(void) {
    printf("== Windows socket test suite ==\n");
    testWinsockInit();
    testSocketAndAddrinfo();
    testInvalidHost();
    printf("== %s (%d failure(s)) ==\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
