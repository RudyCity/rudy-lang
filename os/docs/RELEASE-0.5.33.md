# RudyOS 0.5.33 — /proc/<pid>/fdinfo/<n>

Released 2026-12-08. Descriptor metadata files.

## What is new

* `/proc/<pid>/fdinfo` is a directory listing the open descriptor numbers;
  `/proc/<pid>/fdinfo/<n>` is a readable virtual file rendering
  `pos:`, `flags:` and `mnt_id:` for that descriptor.
* Encoding `PPID_FDINFO_MAGIC | (pid << 5) | fd` keeps fdinfo separate from the
  per-pid file set; stat reports mode 0644 with the rendered size.
* `/proc/self/...` is rewritten to `/proc/<pid>/...` in `sys_open` as well as in
  stat, except for the legacy `/proc/self/fd` text listing.
* Demo runs `cat /proc/self/fdinfo/1 | grep pos:` and prints `fdinfo-ok`
  (the earlier `/dev/null` redirects were dropped because /dev/null is not
  implemented).

## Verified

```
readlink-ok
fdlink-ok
fdinfo-ok
demo        : proc fd exit=0
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 177 / SKIP 0 / FAIL 0**; kernel.bin = **420,228 B** (821 sectors,
padded to 420,352).

## Limits

* `flags:` is synthesised (0 for read ends, 1 otherwise), `mnt_id` is always 0.
* No per-fd `eventfd`/`timerfd`-style metadata; no write support.
