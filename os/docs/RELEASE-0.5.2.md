# RudyOS 0.5.2 — AF_UNIX socketpair

Released 2026-12-08. First socket slice of the 0.6 ABI-breadth work.

## What is new

* `socketpair(AF_UNIX, SOCK_STREAM, 0, sv)` (syscall 53) creates two connected
  endpoints backed by a kernel pipe (4 KiB ring buffer, cooperative blocking).
* `sendto` (44) and `recvfrom` (45) write/read through those endpoints;
  `read`/`write`/`close` also understand the new `FD_SOCK` descriptor kind.
* New freestanding user demo `os/user/socktest.c`: creates a socketpair, sends
  `ping` on one end, receives it on the other and prints `sockpair-ok`. It is
  built as a static ELF, run natively on the host (validation) and executed on
  RudyOS in ring 3.

## Verified

```
demo        : socktest socketpair exit=0
sockpair-ok
```

`os/tools/e2e.ps1` → **PASS 110 / SKIP 0 / FAIL 0** (two new socket checks).
kernel.bin = **381,460 B** (746 sectors, padded to 381,952).

## Limits

* Only `AF_UNIX`/`SOCK_STREAM` via `socketpair`; no `socket()/bind()/listen()/
  accept()/connect()` yet, and no `AF_INET` socket API over the kernel TCP stack.
* The two endpoints share one buffer (send from either side is readable by both),
  which is enough for the ping-pong contract but not full POSIX stream
  semantics; documented as such.
* futex and the full Linux-guest boot (H34) remain open.
