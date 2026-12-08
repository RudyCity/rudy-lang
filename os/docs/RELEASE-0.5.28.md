# RudyOS 0.5.28 — /proc/<pid>/fd

Released 2026-12-08. Per-process descriptor directory.

## What is new

* `/proc/<pid>/fd` is a directory (kind 9) listing one entry per open descriptor
  of that task (`0`, `1`, ...), reported as DT_LNK; `ls /proc/<pid>/fd` and
  `[ -d /proc/<pid>/fd ]` both work.
* Stat and open paths recognise the trailing `/fd` without needing `strstr`
  (the kernel has no libc string search).

## Verified

```
demo        : proc fd exit=0
procfd-ok
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 171 / SKIP 0 / FAIL 0**; kernel.bin = **410,916 B** (803 sectors,
padded to 411,136).

## Limits

Entries are listed by number only; reading a link (`readlink`) and per-fd
`fdinfo` are not implemented. `/proc/<pid>/fd/<n>` cannot be opened as a file.
