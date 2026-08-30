/* test_socket_posix.c
 * POSIX-specific socket regression tests (Linux / macOS / BSD).
 * Compiled only when _WIN32 is NOT defined (gated by CMake).
 *
 * Verifies:
 *  - getaddrinfo("localhost", ...) returns a non-NULL result
 *  - getaddrinfo() on a bogus host returns a non-zero error code
 *  - socket(AF_INET, SOCK_STREAM) returns a non-negative fd
 *  - close() on a valid fd succeeds
 */
#include "rudy/common.h"

#include <stdio.h>
#include <string.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netdb.h>
#include <unistd.h>
#include <errno.h>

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

static void testAddrinfoLocalhost(void) {
    struct addrinfo hints;
    struct addrinfo* res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    int rc = getaddrinfo("localhost", NULL, &hints, &res);
    ASSERT(rc == 0 && res != NULL, "getaddrinfo(\"localhost\") returns a result");
    if (res) freeaddrinfo(res);
}

static void testInvalidHost(void) {
    struct addrinfo hints;
    struct addrinfo* res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    int rc = getaddrinfo("this.host.should.never.resolve.invalid", NULL, &hints, &res);
    ASSERT(rc != 0, "getaddrinfo of bogus host returns a non-zero error code");
    if (res) freeaddrinfo(res);
}

static void testSocketLifecycle(void) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        ASSERT(0, "socket(AF_INET, SOCK_STREAM) returns a valid fd");
        return;
    }
    ASSERT(1, "socket(AF_INET, SOCK_STREAM) returns a valid fd");
    int rc = close(fd);
    ASSERT(rc == 0, "close() on a valid fd succeeds");
}

int main(void) {
    printf("== POSIX socket test suite ==\n");
    testAddrinfoLocalhost();
    testInvalidHost();
    testSocketLifecycle();
    printf("== %s (%d failure(s)) ==\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
