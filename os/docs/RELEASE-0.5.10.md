# RudyOS 0.5.10 — /proc/loadavg + /proc/stat (busybox uptime)

Released 2026-12-08. Completes the /proc set busybox `uptime` needs.

## What is new

* `/proc/loadavg`: `0.00 0.00 0.00 1/1 <pid>` (no scheduler load accounting
  yet, values are fixed).
* `/proc/stat`: `cpu 0 0 ...` line, intr/ctxt/btime, `processes <task_count>`,
  procs_running/procs_blocked.
* `/proc` listing gains `loadavg` and `stat`; both are top-level files.
* Demo: `busybox uptime` now succeeds (reads /proc/uptime and /proc/loadavg),
  and `cat /proc/stat` is exercised.

## Verified

```
demo        : busybox uptime exit=0
demo        : busybox cat /proc/stat exit=0
load average
cpu  0 0 0
```

`os/tools/e2e.ps1` → **PASS 129 / SKIP 0 / FAIL 0** (four new checks).
kernel.bin = **397,508 B** (777 sectors, padded to 397,824).

## Limits

* CPU/load counters are fixed zeros (no per-CPU accounting in the cooperative
  single-CPU scheduler yet); `processes` is live `task_count()`.
