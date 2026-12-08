# RudyOS 0.5.34 — /dev/null, /dev/zero, /dev/tty

Released 2026-12-08. Minimal device nodes so shell redirects work.

## What is new

* New fd kind `FD_DEV` with idx 0/1/2:
  * `/dev/null` — writes discarded, reads EOF;
  * `/dev/zero` — reads return zero bytes (from a static zero page, up to the
    requested length capped at 4 KiB), writes discarded;
  * `/dev/tty` — writes echo to the console, reads EOF.
* `open`/`stat` recognise the three paths; stat reports `S_IFCHR` 0666.
* `readlink` of a `FD_DEV` descriptor names the node.
* Demo: `echo x > /dev/null`, `[ -c /dev/null ]` → `devnull-ok`, and
  `head -c 4 /dev/zero | wc -c`.

## Verified

```
demo        : dev nodes exit=0
devnull-ok
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 179 / SKIP 0 / FAIL 0**; kernel.bin = **424,900 B** (830 sectors,
padded to 424,960).

## Limits

* Three fixed nodes only; no `/dev` directory listing, no `mknod`, no
  `/dev/random`, no PTY.
* `/dev/tty` reads return EOF (no keyboard path yet).
