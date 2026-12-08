# RudyOS 0.5.31 — poll(7)

Released 2026-12-08. Readiness multiplexing for descriptors.

## What is new

* `poll(7)` over up to 64 `struct pollfd`: reports `POLLIN` (data available;
  pipe read end also ready at EOF), `POLLOUT` (pipe write end with space),
  `POLLNVAL` for bad fds. `timeout_ms == 0` is a pure probe; a positive timeout
  polls with 1 ms sleeps up to the deadline.
* New pipe helpers: `pipe_buffered(id)` and `pipe_writers(id)`.
* Userland demo `os/user/polltest.c`: `pipe()`, write one byte, poll the read
  end with timeout 0, expect `revents & POLLIN` → `poll-ok`.

## Verified

```
demo        : poll pipe exit=0
poll-ok
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 176 / SKIP 0 / FAIL 0**; kernel.bin = **418,276 B** (817 sectors,
padded to 418,304).

## Limits

* Files/sockets/stdin are always reported ready; only pipes have real state.
* No `ppoll`, no signal mask integration, no `POLLPRI`/`POLLHUP` bits.
* Positive timeouts busy-sleep in 1 ms steps rather than using the timer queue.
