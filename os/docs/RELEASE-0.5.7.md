# RudyOS 0.5.7 — getsockname for AF_UNIX

Released 2026-12-08. Small socket-ABI addition on top of 0.5.4/0.5.6.

## What is new

* `getsockname` (syscall 51) returns the bound `sockaddr_un` (family 1 + path)
  and its length for an AF_UNIX listener socket.
* The `unixsock` demo now calls `getsockname` after `bind`/`listen`, verifies the
  returned path equals `/tmp/rudy.sock`, prints `unix-name-ok`, then performs the
  existing connect/accept/send/recv round trip and prints `unix-ok`.

## Verified

```
unix-name-ok
unix-ok
demo        : unixsock accept/connect exit=0
```

`os/tools/e2e.ps1` → **PASS 120 / SKIP 0 / FAIL 0** (one new socket check).
kernel.bin = **395,508 B** (773 sectors, padded to 395,776).

## Limits

* Path/abstract namespaces: only pathname sockets; returned length is
  `2 + strlen(path) + 1`.
* No `getpeername`/`shutdown`; connected sockets still share one pipe buffer.
