# RudyOS 0.5.32 — select(23)

Released 2026-12-08. Legacy readiness call on top of the poll helpers.

## What is new

* `select(23)`: up to 64 descriptors, 8-byte `fd_set` bitmaps for read/write,
  optional `timeval`; reports readiness counts and rewrites the sets.
  Readiness is shared with poll through `fd_ready()`.
* `polltest` now also calls `select(p[0]+1, &rset, 0, 0, 0)` on the pipe read
  end and requires a ready bit before printing `poll-ok`.
* Fixed a refactor bug where `sys_poll` lost its `cur_fd()` assignment.

## Verified

```
demo        : poll pipe exit=0
poll-ok
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 176 / SKIP 0 / FAIL 0**; kernel.bin = **419,140 B** (819 sectors,
padded to 419,328).

## Limits

* Only 64 descriptors and 8-byte fd_sets (Linux allows 1024).
* `exceptfds` ignored; no `pselect6`; same readiness approximations as poll
  (files/sockets always ready, only pipes have real state).
