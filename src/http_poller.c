#include "rudy/http_poller.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
typedef WSAPOLLFD PollFd;
#define POLL_CALL WSAPoll
#else
#include <sys/socket.h>
#include <fcntl.h>
#include <unistd.h>
#include <poll.h>
typedef struct pollfd PollFd;
#define POLL_CALL poll
#endif

typedef struct {
    SocketHandle sock;
    void* udata;
} SocketItem;

struct RudyPoller {
    PollFd* fds;
    SocketItem* items;
    int count;
    int capacity;
};

bool rudySetNonBlocking(SocketHandle sock, bool nonBlocking) {
#ifdef _WIN32
    u_long mode = nonBlocking ? 1 : 0;
    return ioctlsocket(sock, FIONBIO, &mode) == 0;
#else
    int flags = fcntl(sock, F_GETFL, 0);
    if (flags < 0) return false;
    flags = nonBlocking ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK);
    return fcntl(sock, F_SETFL, flags) == 0;
#endif
}

RudyPoller* rudyPollerCreate(int maxSockets) {
    if (maxSockets < 64) maxSockets = 1024;

    RudyPoller* poller = (RudyPoller*)calloc(1, sizeof(RudyPoller));
    if (!poller) return NULL;

    poller->capacity = maxSockets;
    poller->count = 0;
    poller->fds = (PollFd*)calloc((size_t)maxSockets, sizeof(PollFd));
    poller->items = (SocketItem*)calloc((size_t)maxSockets, sizeof(SocketItem));

    if (!poller->fds || !poller->items) {
        if (poller->fds) free(poller->fds);
        if (poller->items) free(poller->items);
        free(poller);
        return NULL;
    }

    return poller;
}

bool rudyPollerAdd(RudyPoller* poller, SocketHandle sock, int events, void* udata) {
    if (!poller || poller->count >= poller->capacity) return false;

    short pollEvents = 0;
    if (events & RUDY_POLL_READ)  pollEvents |= POLLIN;
    if (events & RUDY_POLL_WRITE) pollEvents |= POLLOUT;
    pollEvents |= (POLLERR | POLLHUP);

    int idx = poller->count;
    poller->fds[idx].fd = sock;
    poller->fds[idx].events = pollEvents;
    poller->fds[idx].revents = 0;

    poller->items[idx].sock = sock;
    poller->items[idx].udata = udata;

    poller->count++;
    return true;
}

bool rudyPollerModify(RudyPoller* poller, SocketHandle sock, int events, void* udata) {
    if (!poller) return false;

    for (int i = 0; i < poller->count; i++) {
        if (poller->items[i].sock == sock) {
            short pollEvents = 0;
            if (events & RUDY_POLL_READ)  pollEvents |= POLLIN;
            if (events & RUDY_POLL_WRITE) pollEvents |= POLLOUT;
            pollEvents |= (POLLERR | POLLHUP);

            poller->fds[i].events = pollEvents;
            if (udata) poller->items[i].udata = udata;
            return true;
        }
    }
    return false;
}

bool rudyPollerRemove(RudyPoller* poller, SocketHandle sock) {
    if (!poller || poller->count == 0) return false;

    for (int i = 0; i < poller->count; i++) {
        if (poller->items[i].sock == sock) {
            int last = poller->count - 1;
            if (i != last) {
                poller->fds[i] = poller->fds[last];
                poller->items[i] = poller->items[last];
            }
            poller->count--;
            return true;
        }
    }
    return false;
}

int rudyPollerWait(RudyPoller* poller, RudyPollEvent* outEvents, int maxEvents, int timeoutMs) {
    if (!poller || poller->count == 0 || !outEvents || maxEvents <= 0) return 0;

    int nReady = POLL_CALL(poller->fds, (unsigned long)poller->count, timeoutMs);
    if (nReady <= 0) return nReady;

    int outCount = 0;
    for (int i = 0; i < poller->count && outCount < maxEvents; i++) {
        short revents = poller->fds[i].revents;
        if (revents != 0) {
            int ev = 0;
            if (revents & POLLIN)  ev |= RUDY_POLL_READ;
            if (revents & POLLOUT) ev |= RUDY_POLL_WRITE;
            if (revents & (POLLERR | POLLHUP | POLLNVAL)) ev |= RUDY_POLL_ERR;

            outEvents[outCount].sock = poller->items[i].sock;
            outEvents[outCount].events = ev;
            outEvents[outCount].udata = poller->items[i].udata;
            outCount++;
        }
    }
    return outCount;
}

void rudyPollerDestroy(RudyPoller* poller) {
    if (!poller) return;
    if (poller->fds) free(poller->fds);
    if (poller->items) free(poller->items);
    free(poller);
}
