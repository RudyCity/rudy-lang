# RudyOS 0.5.21 — /proc/<pid> directories (busybox ps)

Released 2026-12-08. Per-process introspection.

## What is new

* `/proc/<pid>` is a directory (kind 8) listing `stat`, `status`, `cmdline`,
  `maps`, `comm`; `/proc` listing now includes live pids.
* Opening/stating `/proc/<pid>/<file>` renders that task's data
  (`Name:`, `State:`, `Pid:`, `PPid:` for status; the one-line stat; cmdline;
  fixed maps; comm). FD_PROC encodes `PPID_FD_MAGIC | (pid<<3) | file`.
* Demo: `busybox ps` (exit 0) and `cat /proc/1/status` (`Name: kinit`).

## Verified

```
Name:	kinit
procpid-ok
demo        : proc pid cat exit=0
demo        : busybox ps exit=0
```

`os/tools/e2e.ps1` → **PASS 150 / SKIP 0 / FAIL 0** (four new checks).
kernel.bin = **403,812 B** (789 sectors, padded to 403,968).

## Limits

* pid encoding allows pids up to 2047 and five files per pid; `fd` per pid is
  not exposed.
* `busybox ps` exits 0 but prints no table yet (its parsing expectations are not
  fully met); direct `cat /proc/<pid>/status` is the verified path.


## Follow-up (round 28)

`/proc` now reports live pid entries with DT_DIR (a `g_proc_pid_count` counter and
a dir_entry_type check) so directory-aware readers can detect them. `busybox ps`
still exits 0 without printing a table, so its stat-field expectations are not
fully met; `cat /proc/<pid>/status` remains the verified introspection path.


## Follow-up 2 (round 29)

`/proc/<pid>/stat` now emits the full 24+ field Linux layout (state, ppid, pgrp,
session, tty, flags, fault counters, utime/stime, priority/nice, threads,
starttime, vsize, rss) instead of the short line. `busybox ps` still exits 0
without printing a table, so this is recorded as an unmet expectation rather
than claimed as working; `cat /proc/<pid>/status` remains verified.
