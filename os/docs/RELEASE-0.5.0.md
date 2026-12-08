# RudyOS 0.5.0 — release notes

Released 2026-12-08. This is the first release that includes everything from the
first three masterplan tracks plus the hypervisor work that could be verified in
this environment. Everything below is asserted by `os/tools/e2e.ps1`
(**PASS 103 / SKIP 0 / FAIL 0** on Windows QEMU 11) or has its own serial
evidence in `docs/EVIDENCE.md`.

## What is in 0.5.0

### Processes (v0.4)
* round-robin scheduler with per-task kernel stacks and context switch;
* one address space per task (own CR3, `paging_space_create`);
* `fork`, `vfork`, `clone`, `execve`, `wait4`, `exit`, pipes + `dup2`;
* `busybox sh -c 'echo hi | cat'` prints `hi` (e2e-asserted), plus
  `uname -s && echo chain-ok` and a real static busybox in ring 3.

### Storage (v0.5)
* read-only ext2 mounted at `/ext2` (VFS: ls/cat/stat/getdents, write -> EROFS);
* ext2 in-place write verified host-side with `e2fsck -fn` (exit 0);
* FAT12 read-only mounted at `/fat` (1.44 MB image built by the toolchain);
* writable RFS at `/disk` (create/truncate/read/write) and a raw-sector scratch
  area that persists across reboots.

### Rudy on RudyOS (v0.5)
* static musl-built Rudy runtime (5,182,144 B) loaded from disk and run in ring 3;
* R1 `print`, R2 RFS file I/O, R2b ext2 script, R3 `import`, R4 breadth +
  `os.listdir`, R5 FAT script — all e2e-asserted.

### Hypervisor (v0.6 track, partial)
* AMD SVM probe, VMCB/VMRUN/VMMCALL, HLT shutdown intercept, emulated UART,
  PIC/PIT/keyboard/PCI/ATA/CMOS/DMA/VBE device model;
* guest payload from RFS and a bootloader-style stage2 loaded from disk;
* nested paging (`npt ok` with 2 MiB PS leaves) and event injection
  (`guest inject exc/int ... event delivered`) verified on QEMU 11 TCG and on
  WSL QEMU 8.2 + KVM (real AMD SVM) on successful runs;
* still **not** achieved: Windows/Android guest boot (needs stable nested KVM +
  BIOS/ACPI or a Linux boot-protocol loader; Alpine bzImage/initramfs assets and
  the H34 plan are recorded in `docs/KVM-PLAN.md`).

## Explicit limits

* Windows/Android does not boot inside RudyOS. No claim beyond the markers above.
* Nested KVM on this WSL host is intermittent (some runs flood the serial port or
  stop in the loader). The Windows QEMU 11 e2e is the deterministic gate.
* v0.5's sockets (`AF_UNIX`), futex and `/proc` stubs are **not** in this release;
  they carry over to 0.6 (see `docs/V0.5-PLAN.md`).
* Booting on physical hardware is still unverified.

## Verification

```
os/tools/e2e.ps1          -> PASS 103 / SKIP 0 / FAIL 0
kernel.bin                -> 373,012 B = 729 sectors (padded to 373,248)
```

Evidence artifacts: `docs/evidence/`, summary and hashes in `docs/EVIDENCE.md`.
