# App Compatibility Roadmap — Linux, Windows, Android

**Read this first:** RudyOS 0.2.0 can run a few statically linked Linux ELF64
binaries written against raw syscalls; it cannot run ordinary Linux applications,
Windows applications or Android applications. The 0.2.0 kernel has a first
ring-3 boundary, a small Linux syscall ABI, a static ELF64 loader and a read-only
ramfs, but no scheduler, no per-process address space, no dynamic linker and no
persistent filesystem. Any claim that a fresh kernel of this size “runs Windows
apps” would be false. This document explains exactly what each target requires,
what is realistic, and the order in which it can be built.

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

### A1. Static Linux ELF64 (`hello`, `busybox`-class tools) — DONE in 0.2.0, verified in QEMU

Prerequisites in RudyOS:

| Requirement | Status | Work |
|---|---|---|
| Ring 3 (user mode) | DONE in 0.2.0 (verified in QEMU) | TSS `RSP0` + `enter_user()`/`user_return()`, `iretq` to CPL 3 |
| Per-process address space | missing | page-table clone, `mmap` region bookkeeping; 0.2.0 only flips U/S on shared 2 MiB pages |
| Syscall entry | DONE in 0.2.0 (verified in QEMU) | DPL-3 `int 0x80` gate and `syscall`/`LSTAR` entry sharing one dispatch table |
| ELF64 loader | DONE in 0.2.0 (verified in QEMU) | `ET_EXEC` validation, `PT_LOAD` copy, bss zero, stack frame |
| Core syscalls (6 in 0.2.0) | `read/write/open/close/getpid/exit` | the remaining ~34 (`mmap/munmap/brk/fstat/clock_gettime/openat`, …); `mmap`/`brk` return `ENOSYS` today |
| Filesystem for `open` | DONE in 0.2.0: read-only ramfs | FAT/ext2 read, writable tmpfs, persistence |
| Scheduler | missing | round-robin tick scheduler, `fork`/`execve`/`wait4` |

What it unlocks: statically linked C programs that only issue raw syscalls — e.g.
a “hello world” written with inline `syscall` instructions, a static `busybox`
subset, static Go/Rust binaries (they bring their own runtime and mostly use the
core syscalls above).

What 0.2.0 actually demonstrates: `/apps/hello` (assembly) and `/apps/capp` (C,
no libc) are validated as `ET_EXEC` Linux ELF64 images, loaded at `0x400000`,
run in ring 3 at boot, print through `write(1, ...)`, call `getpid`, and return to
the kernel shell via `exit(0)`. No scheduler, no `fork`, no libc, no dynamic
linking, no `mmap`.

v0.3.0 additionally loads and starts a REAL prebuilt Alpine busybox
1.36.1 (1 MB) from disk in ring 3; its `uname`/`echo` applets print correct
output **and exit cleanly (status 0)**, `busybox ls /` and `ls /apps` list
files through a VFS-lite layer, and musl-static printf/write/writev
probes verify the ABI (writev returns 0x1e = 30). The earlier "write error /
exit 141" symptom was a syscall return-path bug (post-pop `%ax` segment reload
clobbering RAX with 0x23); see EVIDENCE.md for the root cause and transcript.
Verified on 2026-12-06 in QEMU: `[user] exec /apps/hello entry=0x400000`,
`Hello from a static Linux ELF on RudyOS!`, `pid: 35`, `[user] exited code=0`,
`demo        : /apps/hello exit=0`, and the same sequence for `/apps/capp`
(`C app on RudyOS: static ELF, no libc.`). Kernel image: 47,812 bytes flat
binary (94 sectors in the disk image, padded to 48,128); hello blob 4,560 bytes,
capp blob 4,688 bytes. See [EVIDENCE.md](EVIDENCE.md).

Estimated effort: **2–4 engineer-months** for a credible static-binary ABI
(estimate, not a promise).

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
0.2  ring 3 + ELF64 + 6 syscalls + ramfs         → DONE (static Linux ELF64 binaries run)
0.3  scheduler/fork/exec, FAT/ext2 read, TLS-lite → future work: usable Linux tooling
0.4  sockets/AF_UNIX, signals, futex, /proc stubs → future work: glibc binaries start working
0.5  KVM guest (Windows, Linux distros)           → future work: real Windows/Linux apps
0.6  Android VM image on the same hypervisor      → future work: Android apps
0.7  (optional) Wine port on the Linux ABI        → future work: native-feeling Win32 apps
```

The hypervisor route (0.5/0.6) is the honest answer to “Windows + Linux +
Android apps in one OS”: you get genuine compatibility by running the genuine
platforms, virtualized, inside RudyOS — instead of a compatibility layer that
would take a decade to reach parity.

## 5. What RudyOS should *not* do

* Claim native Windows/Android app support before it exists.
* Fake compatibility with wrappers that shell out to the host (that is not an OS).
* Build a half-isolated userland: ring 3 without a proper syscall boundary and
  page-table switch is a security illusion.

## 6. Milestone delivered in 0.2.0

**0.2.0 demo (DONE, verified 2026-12-06):** a statically linked Linux ELF64 binary
that issues `write(1, ...)` and `exit(0)` via raw `syscall`, loaded by the RudyOS
ELF loader into ring 3, printing to the framebuffer console, exiting back to the
kernel shell. That is a real, verifiable “Linux binary ran on RudyOS” milestone —
small, honest, and the foundation for everything above.
