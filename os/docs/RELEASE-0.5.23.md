# RudyOS 0.5.23 — busybox free/date/hostname

Released 2026-12-08. More applets verified through the WSL gate.

## What is new

* Demo runs `busybox free`, `busybox date` and `busybox hostname`; all succeed
  (`free` prints the Mem: line from /proc/meminfo, hostname prints `rudyos`).
* No kernel changes were needed.

## Verified

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 160 / SKIP 0 / FAIL 0**; kernel.bin = **404,356 B** (790 sectors,
padded to 404,480).

`date` output depends on the emulated clock; only its exit status is asserted.
