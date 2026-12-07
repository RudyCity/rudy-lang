# App Compatibility Roadmap — Linux, Windows, Android

**Read this first:** RudyOS 0.3.0 runs a real statically linked Linux binary —
Alpine busybox 1.36.1 — from disk in ring 3, plus a handful of small static
ELF64 demos; it cannot run ordinary Linux applications, Windows applications or
Android applications. The 0.3.0 kernel has a ring-3 boundary, a Linux syscall
ABI (~50 numbers, several of them stubs), a static ELF64 loader with a real SysV
initial stack, a disk-loaded app image and a read-only ramfs with a VFS-lite
`ls` path, but no user-process scheduler, no per-process address space, no
dynamic linker, no signals/sockets and no persistent filesystem. Any claim that
a fresh kernel of this size “runs Windows apps” would be false. This document
explains exactly what each target requires, what is realistic, and the order in
which it can be built. Milestone numbers follow the canonical sequence defined
once in [../README.md §8](../README.md#8-roadmap).

## 0. The compatibility problem in one paragraph

Applications are not executed by a kernel — they are executed by a *platform
ABI*. A Windows `.exe` expects the NT native API (`NtCreateFile`,
`NtAllocateVirtualMemory`, …) plus the Win32 layer (`kernel32`, `user32`,
`gdi32`, …) and PE loading with relocations/imports/TLS. A Linux binary expects
the Linux syscall numbers and calling convention, the ELF loader, `/proc`,
`/sys`, and usually glibc, `ld.so`, libpthread and friends. An Android app expects
the Android stack on top of Linux: Binder IPC, ashmem, `gralloc`/
`SurfaceFlinger`, the ART runtime with DEX/ART images, and the Java framework.
None of this comes for free with a kernel.

A kernel can only provide two of these things cheaply: **memory and CPU**. Every
ABI listed above is a large userspace subsystem, and the Windows and Android ones
are tens of millions of lines in their reference implementations.

## 1. Track A — Linux binaries (feasible, staged)

### A1. Static Linux ELF64 (`hello`, `busybox`-class tools) — DONE in 0.2.0, extended in 0.3.0

Prerequisites in RudyOS:

| Requirement | Status | Work |
|---|---|---|
| Ring 3 (user mode) | DONE in 0.2.0 (verified in QEMU) | TSS `RSP0` + `enter_user()`/`user_return()`, `iretq` to CPL 3 |
| Per-process address space | **missing** (v0.4 work) | page-table clone per task with its own CR3; 0.2.0/0.3.0 only flip U/S on shared 2 MiB pages |
| Syscall entry | DONE in 0.2.0 (verified in QEMU) | DPL-3 `int 0x80` gate and `syscall`/`LSTAR` entry sharing one dispatch table |
| ELF64 loader | DONE in 0.2.0 (verified in QEMU) | `ET_EXEC` validation, `PT_LOAD` copy, bss zero; 0.3.0 adds up to 32 Phdrs and a real `argc`/`argv`/`auxv` stack |
| Syscalls | DONE through 0.3.0: ~50 Linux numbers dispatched (`read`/`write`/`open`/`close`/`getpid`/`exit`, `brk`, `mmap`, `uname`, `arch_prctl`, `getrandom`, `clock_gettime`, `writev`/`readv`, `openat`, `fstat`, `getdents64`, `rt_sigaction`, …), several as stubs | real signals/futex semantics, `clone`, `wait4`, `execve`; `mmap`/`brk` are accepted but there is still no demand paging or heap accounting |
| Filesystem for `open` | DONE: read-only ramfs, external disk-loaded file, VFS-lite synthetic directories for `ls` | writable tmpfs, FAT/ext2 read, persistence (ext2 read is in progress for v0.4) |
| Scheduler | **partly landed** (v0.4 M2, commit `9aa4679`): cooperative `task_switch()` across kernel tasks | user processes under the scheduler, preemption, `fork`/`execve`/`wait4`, pipes |

The scheduler (M2 scaffolding landed, user-process scheduling still missing) and
the per-process address space are the v0.4 deliverables; see
[../README.md §8](../README.md#8-roadmap) and [V0.4-PLAN.md](V0.4-PLAN.md).

What it unlocks: statically linked C programs that only issue raw syscalls — e.g.
a “hello world” written with inline `syscall` instructions, a static `busybox`
subset, static Go/Rust binaries (they bring their own runtime and mostly use the
core syscalls above).

What 0.2.0 demonstrated: `/apps/hello` (assembly) and `/apps/capp` (C, no libc)
are validated as `ET_EXEC` Linux ELF64 images, loaded at `0x400000`, run in ring
3 at boot, print through `write(1, ...)`, call `getpid`, and return to the kernel
shell via `exit(0)`. No scheduler, no `fork`, no libc, no dynamic linking, no
`mmap`.

What 0.3.0 delivered (verified 2026-12-07 in QEMU; transcript in
[EVIDENCE.md](EVIDENCE.md)): the real, unmodified Alpine `busybox-static` 1.36.1
binary is read from raw disk LBA 2048 by the ATA PIO driver (payload 1,025,960
bytes = 2,004 sectors; the kernel registers it as `/bin/busybox` with the
sector-padded length 1,026,048), parsed, mapped and entered at `0x401eb9`. Its
`uname -a` and `echo` applets print correct output **and exit cleanly
(status 0)**; `busybox ls /` and `ls /apps` list files through a VFS-lite layer;
musl-static printf/write/writev probes verify the ABI (`writev_ret r=0x1e` = 30).
The earlier “write error / exit 141” symptom was one syscall return-path bug —
`kernel/syscall_entry.S` reloaded the user data selector into `%ax` after
`popq %rax`, so every SYSCALL return value became `0x23` (35) — fixed in commit
`ae4c84c`; the ring-3 `ls` VFS-lite path landed in `244883d`. The build's
generated artifacts (disk image, demo blobs) moved from Python scripts to Rudy
programs in `c3f8ce1` (`image.rdy`/`emit_blob.rdy`, with POSIX shell fallbacks
for clean checkouts — no Python in the build). The 0.3.0 kernel image is
321,692 bytes (629 sectors in the disk image, padded to 322,048; the Docker
build stage's Debian GCC 12.2 produces 321,484 bytes from the same source). The
bundled demos are still 4,560 bytes (`hello`) and 4,688 bytes (`capp`).

Estimated effort: **2–4 engineer-months** for a credible static-binary ABI
(estimate, not a promise). The remaining big items are the process model
(v0.4), then sockets/signals/futex/`/proc` (v0.5).


**v0.4 (2026-12-07) — process model, verified in QEMU.** RudyOS now has a
cooperative round-robin scheduler, one address space per process (own CR3, own
2 MiB frames for image/heap/stack), `fork`, `vfork`/`clone(CLONE_VM)`, `execve`,
`wait4`, zombie reaping, kernel pipes with blocking read/write, and
`dup2`/`dup3`-class descriptor plumbing. `busybox sh -c 'echo hi | cat'` and
`busybox sh -c 'uname -s && echo chain-ok'` both exit 0 (e2e checks 22/22). This
is the first stage where a real shell can orchestrate processes; it is still a
cooperative scheduler without preemption or SIGCHLD delivery, and the next
milestone (v0.5) remains sockets/signals/futex/`/proc` for glibc binaries.
### A2. Dynamically linked Linux binaries (glibc) — much larger

Adds: `ld.so` support (ELF interpreter, symbol resolution, lazy binding),
futexes, robust futex lists, TLS (`arch_prctl`), signals (`rt_sigaction`,
`sigaltstack`, `ucontext`), `clone` with shared VM, `/proc/self/*`, `sysconf`,
`epoll`, `eventfd`, `timerfd`, `inotify`, netlink-lite, `AF_UNIX`, `AF_INET`
sockets for real apps, locale/timezone data, NSS stubs. This is the difference
between “runs a binary” and “runs an application”; glibc alone is a long tail of
subtle behaviour. Estimate: **12–24 engineer-months** to a broad but still
incomplete ABI.

### A3. Practical shortcut for Track A

Run a Linux *personality* as a first-class guest instead of pretending to be
Linux: ship a Linux kernel as a **KVM guest** inside RudyOS (see section 4). This
is how serious hypervisors deliver foreign app support quickly, and it avoids
reimplementing glibc semantics.

## 2. Track B — Windows applications (very large, two viable strategies)

### B1. Native Win32/NT compatibility layer (Wine-style), inside RudyOS

Required: PE32+ loader (sections, relocations, imports, TLS callbacks, SEH),
NT syscall surface (`Nt*`/`Zw*`), object manager namespaces, registry, Win32
subsystem (`user32`/`gdi32`/`combase`/`ws2_32`/`msvcrt`), D3D/OpenGL bridging,
synchronization primitives, and a graphics stack with a compositor.

Reality check: Wine is ~30 years old, millions of lines, and still has an
application compatibility database. Reimplementing it is a multi-year program,
not a kernel feature. The cheaper variant is **porting Wine to run on Track A**
(that is exactly what Wine-on-Linux is) — which means Track A must be solid first.

Estimate: **3–6 engineer-years** for a Wine-level layer built from scratch;
“port Wine” is smaller but still massive and legally/technically non-trivial.

### B2. Virtualize Windows (pragmatic, recommended for v1.0)

Provide a KVM-compatible hypervisor in RudyOS and boot a licensed Windows image
in a guest VM with virtio-gpu input/display. Users get real Windows apps in a
window, with real Windows compatibility, without reimplementing Win32.
Requirements: Intel VT-x/AMD-V, EPT/NPT, VMCS/APICv, ACPI, PCI, virtio devices —
all substantial but bounded and well-documented kernel work.

Estimate: **6–12 engineer-months** for a minimal usable x86 hypervisor with
virtio-gpu and input passthrough (estimate).

## 3. Track C — Android applications (needs the whole Android stack)

An APK requires: ART runtime (DEX/ART/OAT, JIT), Binder IPC, `ashmem`/`memfd`,
`gralloc` buffers, `SurfaceFlinger` composition, the Android framework (Java,
`ActivityManager`, `PackageManager`), and a HAL. Android’s own documentation
states the runtime is tied to the Linux kernel interfaces it uses.

Realistic routes, in increasing order of effort:

1. **VM guest** (recommended): run Android-x86 or a Waydroid-style image in the
   KVM guest from section B2. Android already supports x86_64 and virtio.
2. **Container-on-Linux-ABI**: implement enough of Track A to host a Linux
   container runtime, then run Waydroid-style images (Binder + ashmem nodedevices).
3. **Native port of ART + Binder + SurfaceFlinger**: effectively a multi-year
   Android platform port; not planned.

Estimate for route 1: mostly shared with section B2 (**+2–4 engineer-months** for
Android VM integration, GPU buffers and input mapping).

## 4. Recommended sequence

```
0.2  ring 3 + ELF64 + core syscalls + ramfs            → DONE (static Linux ELF64 binaries run)
0.3  ATA PIO disk binaries (real Alpine busybox), VFS-lite → DONE
0.4  process model: scheduler, per-task CR3, fork/exec/wait4, pipes
                                                       → IN PROGRESS (V0.4-PLAN.md)
0.5  sockets/AF_UNIX, signals, futex, /proc stubs      → future work: glibc binaries start working
0.6  KVM guest (Windows, Linux distros)                → future work: real Windows/Linux apps
0.7  Android VM image on the same hypervisor           → future work: Android apps
0.8  (optional) Wine port on the Linux ABI             → future work: native-feeling Win32 apps
```

This is the canonical numbering defined once in
[../README.md §8](../README.md#8-roadmap); if the two ever disagree, that
section wins.

The hypervisor route (0.6/0.7) is the honest answer to “Windows + Linux +
Android apps in one OS”: you get genuine compatibility by running the genuine
platforms, virtualized, inside RudyOS — instead of a compatibility layer that
would take a decade to reach parity.

## 5. What RudyOS should *not* do

* Claim native Windows/Android app support before it exists.
* Fake compatibility with wrappers that shell out to the host (that is not an OS).
* Build a half-isolated userland: ring 3 without a proper syscall boundary and
  page-table switch is a security illusion.

## 6. Milestones delivered so far

**0.2.0 demo (DONE, verified 2026-12-06):** a statically linked Linux ELF64 binary
that issues `write(1, ...)` and `exit(0)` via raw `syscall`, loaded by the RudyOS
ELF loader into ring 3, printing to the framebuffer console, exiting back to the
kernel shell. That is a real, verifiable “Linux binary ran on RudyOS” milestone —
small, honest, and the foundation for everything above.

**0.3.0 demo (DONE, verified 2026-12-07):** the real Alpine busybox 1.36.1 binary
is read from the disk image and its `uname`, `echo`, `ls /` and `ls /apps`
applets run in ring 3 and exit 0, while the kernel keeps serving the HTTP
dashboard. It is still one user task at a time — the process model is v0.4 work.
