# RudyOS 0.5.8 — getpeername and shutdown for AF_UNIX

Released 2026-12-08. Two more socket ABI calls.

## What is new

* `getpeername` (syscall 52): returns an `AF_UNIX` family sockaddr for a socket
  descriptor (family=1, length 2). The unixsock demo verifies the family/length
  and prints `unix-peer-ok`.
* `shutdown` (syscall 48): `SHUT_WR`/`SHUT_RDWR`/`SHUT_RD` drop the matching
  pipe endpoint references; the demo calls `SHUT_WR` after sending and still
  receives the buffered data on the accepted socket.

## Verified

```
unix-name-ok
unix-peer-ok
unix-ok
demo        : unixsock accept/connect exit=0
```

`os/tools/e2e.ps1` → **PASS 121 / SKIP 0 / FAIL 0** (one new socket check).
kernel.bin = **396,260 B** (774 sectors, padded to 396,288).

## Limits

* `getpeername` reports the AF_UNIX family only; peer paths are not tracked per
  connection.
* `shutdown` acts on the shared connection pipe, so semantics stay rendezvous-
  like rather than full duplex POSIX streams.
