#ifndef RUDY_HTTP_POLLER_H
#define RUDY_HTTP_POLLER_H

#include "rudy/common.h"
#include "rudy/web/http_server.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RUDY_POLL_READ  (1 << 0)
#define RUDY_POLL_WRITE (1 << 1)
#define RUDY_POLL_ERR   (1 << 2)

typedef struct {
    SocketHandle sock;
    int events;
    void* udata;
} RudyPollEvent;

typedef struct RudyPoller RudyPoller;

RudyPoller* rudyPollerCreate(int maxSockets);
bool rudyPollerAdd(RudyPoller* poller, SocketHandle sock, int events, void* udata);
bool rudyPollerModify(RudyPoller* poller, SocketHandle sock, int events, void* udata);
bool rudyPollerRemove(RudyPoller* poller, SocketHandle sock);
int rudyPollerWait(RudyPoller* poller, RudyPollEvent* outEvents, int maxEvents, int timeoutMs);
void rudyPollerDestroy(RudyPoller* poller);

bool rudySetNonBlocking(SocketHandle sock, bool nonBlocking);

#ifdef __cplusplus
}
#endif

#endif // RUDY_HTTP_POLLER_H
