# RudyOS 0.5.1 — /proc virtual files

Released 2026-12-08. Adds the `/proc` slice of the v0.5 ABI-breadth plan (S4).

## What is new

Read-only virtual files served by the kernel (no on-disk backing):

| Path | Content |
|---|---|
| `/proc/cpuinfo` | processor 0, vendor_id RudyOS, model name, flags (`svm npt`) |
| `/proc/meminfo` | MemTotal/MemFree/MemAvailable (kB), Buffers/Cached/SwapTotal |
| `/proc/version` | `Linux version 0.5.1 (RudyOS) ...` |
| `/proc/uptime` | seconds since boot |
| `/proc/self/status` | Name/State/Pid/PPid/Uid/Gid of the calling task |
| `/proc/self/stat` | one-line stat of the calling task |

`/proc` itself is a listable directory (`busybox ls /proc` shows cpuinfo,
meminfo, version, uptime and self), and stat on the virtual files/dir works.

Implementation: `FD_PROC` descriptor kind; the content is generated on
read/lseek/stat, so no ramfs entry is needed. Writes to `/proc/*` return EROFS.

## Verified

Alpine busybox in ring 3 reads the files:

```
demo        : busybox cat /proc/meminfo exit=0
demo        : busybox cat /proc/cpuinfo exit=0
MemTotal:       ... kB
vendor_id       : RudyOS
```

`os/tools/e2e.ps1` → **PASS 108 / SKIP 0 / FAIL 0** (four new /proc checks in
both the PowerShell and Linux harnesses). kernel.bin = **374,900 B** (733
sectors, padded to 375,296).

## Still open (0.6)

* sockets (`AF_UNIX`, then `AF_INET`), futex;
* Windows/Android guest boot (stable nested KVM + BIOS/ACPI or Linux boot
  protocol, see `docs/KVM-PLAN.md` H34);
* physical-hardware boot remains unverified.
