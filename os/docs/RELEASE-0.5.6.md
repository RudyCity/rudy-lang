# RudyOS 0.5.6 — /proc/self/maps and /proc/self/cmdline

Released 2026-12-08. Two more /proc virtual files.

## What is new

* `/proc/self/maps`: the task's address windows in Linux maps format
  (`00400000-00800000 r-xp ... /apps/<name>`, heap, mmap window, stack).
* `/proc/self/cmdline`: the task name NUL-terminated.
* Both are generated on read/stat like the other `/proc` files; `/proc` listing
  is unchanged (`ls /proc` still only lists cpuinfo/meminfo/version/uptime/self,
  because maps/cmdline live under `self/`).

## Verified

```
demo        : busybox cat /proc/self/maps exit=0
demo        : busybox cat /proc/self/cmdline exit=0
00400000-00800000 r-xp 00000000 00:00 0 /apps/cat
busybox
```

`os/tools/e2e.ps1` → **PASS 119 / SKIP 0 / FAIL 0** (four new checks).
kernel.bin = **395,076 B** (772 sectors, padded to 395,264).

## Limits

* The maps text is a static snapshot of RudyOS's fixed user windows, not a live
  walk of the task's page tables.
* cmdline contains the task name only (no argv strings).
