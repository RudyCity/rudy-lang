# RudyOS 0.5.4 — AF_UNIX bind/listen/accept/connect

Released 2026-12-08. Second socket slice for the 0.6 ABI breadth.

## What is new

* `socket(AF_UNIX, SOCK_STREAM)` (41) creates a socket backed by a kernel pipe.
* `bind` (49) registers a listener path (up to 4 listeners, sockaddr_un family 1).
* `listen` (50) marks the bound socket as accepting.
* `connect` (42) finds the listener by path, allocates the connection pipe and
  queues it on the listener (client fd is rebound to that pipe).
* `accept` (43) returns a new `FD_SOCK` for the queued connection (or EAGAIN
  when the queue is empty).
* Freestanding demo `os/user/unixsock.c`: bind+listen, connect a client socket,
  accept the queued connection, send "hello" and receive it on the accepted
  socket, then print `unix-ok`.

## Verified

```
demo        : unixsock accept/connect exit=0
unix-ok
```

`os/tools/e2e.ps1` → **PASS 114 / SKIP 0 / FAIL 0** (two new socket checks).
kernel.bin = **393,476 B** (769 sectors, padded to 393,728).

## Limits

* Endpoints still share one pipe buffer (send/receive from either side reads the
  same stream), so this is a rendezvous/accept test rather than full duplex
  stream semantics.
* No `AF_INET`, no `getsockname`/`getpeername`, no `shutdown`, no non-blocking
  accept (accept returns EAGAIN; callers must poll/yield).
* Listener entries are keyed by fd only (fork inheritance works); closing a
  listener fd does not yet free its table slot.
