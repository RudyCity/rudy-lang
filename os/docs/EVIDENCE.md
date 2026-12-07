# RudyOS — Verification Evidence

All artifacts here were produced by the commands below on 2026-12-07 from the
working tree (the v0.3.0 run: `api-status.json`, `boot-serial.log`,
`dashboard.html` and `http-headers.txt` at 05:06, `desktop.png` at 05:13). The
serial logs are the kernel's COM1 output, the HTML/JSON are the bytes the
kernel's TCP stack transmitted, and the PNG is a QEMU screendump of the
framebuffer the kernel drew. Nothing is mocked.

## Environment

| Item | Value |
|---|---|
| Host | Windows, QEMU for Windows extracted under `build/qemu-win64` |
| QEMU | 11.1.93, firmware SeaBIOS |
| Build environment | WSL2 Ubuntu 24.04 |
| Compiler | `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0` |
| Docker build stage | Debian bookworm GCC 12.2.0 — same source, slightly different kernel bytes: 321,484 (628 sectors) vs 321,692 (629 sectors) from the WSL build |
| Linker / assembler | GNU ld 2.42, GNU as 2.42 |
| Image/blob tools | Rudy interpreter (`build-wsl-gcc/rudy`), `os/tools/image.rdy` + `emit_blob.rdy`; POSIX shell twins for clean checkouts |
| Screenshot (host, optional) | Python 3.14 + `os/tools/screenshot.py` (PPM→PNG only; not part of the build) |
| VM | 256 MB RAM, raw IDE disk, `-vga std`, e1000 NIC, hostfwd 8090→guest:80 |

## End-to-end harness

```
powershell -NoProfile -ExecutionPolicy Bypass -File os\tools\e2e.ps1
  [PASS] build (os/tools/rebuild.ps1)
  [PASS] boot marker: ring 3 + int 0x80
  [PASS] boot marker: network     : 10.0.2.15
  [PASS] boot marker: desktop     : framebuffer UI online
  [PASS] ring-3 marker: [user] exec /apps/hello
  [PASS] ring-3 marker: [user] exited code=0
  [PASS] ring-3 marker: demo        : /apps/hello exit=0
  [PASS] ring-3 marker: Hello from Alpine busybox on RudyOS!
  [PASS] ring-3 marker: demo        : busybox ls / exit=0
  [PASS] ring-3 marker: demo        : busybox ls /apps exit=0
  [PASS] ring-3 marker: demo        : busybox uname exit=0
  [PASS] ring-3 marker: demo        : busybox echo exit=0
  [PASS] GET / -> HTTP 200
  [PASS] GET / -> Content-Length header
  [PASS] evidence: dashboard.html + http-headers.txt saved
  [PASS] GET /api/status -> JSON with ok:true
  [PASS] evidence: desktop.png captured via HMP screendump
  [PASS] evidence: boot-serial.log copied from os/build/serial.log
  PASS 18    SKIP 0    FAIL 0
  RESULT: PASS
```

# v0.3 — a real static Linux binary from disk (busybox)

## What was added

* **ATA PIO driver** (`kernel/ata.c`): reads the app image from raw disk LBA 2048
  (28-bit LBA, per-sector PIO) into the identity-mapped buffer at `0x0C000000`.
* **External ramfs files**: `ramfs_add_external()` registers the app image in
  ramfs without copying it into the 512 KiB arena. The 1,025,960-byte busybox
  payload occupies 2,004 sectors; the registered length is the sector-padded
  1,026,048 bytes (`boot-serial.log`: `/bin/busybox` len=1026048).
* **ELF loader v0.3**: accepts `e_phnum` up to 32 (busybox has 9 program headers:
  4 `PT_LOAD`, GNU_PROPERTY, GNU_STACK, GNU_RELRO, …), collects only `PT_LOAD`,
  and builds a real SysV initial stack (`argc`, `argv[]`, `envp`, `auxv` with
  AT_PAGESZ/AT_PHDR/AT_PHENT/AT_PHNUM/AT_ENTRY/AT_NULL).
* **Linux syscall layer v0.3**: adds `arch_prctl` (ARCH_SET_FS/GET_FS via MSR
  0xC0000100), `brk`, `mmap/mprotect/munmap`, `set_tid_address`,
  `set_robust_list`, `rt_sigaction/procmask/sigaltstack`, `getrandom`,
  `uname`, `clock_gettime/gettimeofday`, `writev/readv`, `ioctl`, `fstat`,
  `newfstatat`, `lseek`, `openat`, `getcwd`, `prlimit64`, `setuid/setgid`,
  `exit_group`, … (unknown numbers still log once and return `-ENOSYS`).
* **Watchdog**: a single ring-3 task runs without a scheduler, so user programs
  are bounded to 3 s of wall clock; expiry returns to the kernel with code 124.
* **User-fault recovery**: a ring-3 `#GP`/page fault no longer panics the
  machine. The task is killed with code `128 + vector`, the kernel shell and the
  HTTP server keep running.

## Disk layout (2 MiB image)

```
LBA 0        boot stage 1
LBA 1..      boot stage 2
LBA 64..     kernel flat binary (321,692 bytes = 629 sectors, padded to 322,048)
LBA 2048..   busybox image (1,025,960 bytes = 2004 sectors)
```

The boot banner in `boot-serial.log` confirms the kernel sector count
(`boot drive  : 0x80  kernel: 629 sectors`). The Docker build stage (Debian
GCC 12.2.0) produces a 321,484-byte kernel (628 sectors) from the same source;
sizes are comparable only within one toolchain.

Busybox identity: Alpine `busybox-static-1.36.1-r31`, ELF64 `ET_EXEC`,
`EM_X86_64`, entry `0x401eb9`, statically linked, SHA-256
`6d4ae568988ee24beb9dac4afdac4df67f90bbaed6ca47628da35ff5eb632a4c`.

## Diagnostic transcript before the fix (QEMU, 2026-12-06, earlier build)

```
[user] exec /bin/busybox entry=0x401eb9
Linux rudyos 0.3.0 RudyOS 0.3.0 x86_64 Linux
_64 Linux
...
[user] exited code=0
demo        : busybox uname exit=0
[user] exec /bin/busybox entry=0x401eb9
Hello from Alpine busybox on RudyOS!
!
echo: write error
[user] fault vec=13 err=0 rip=0x4a21e7 cs=1b -- killing user task
[user] exited code=141
demo        : busybox echo exit=141
xterm-style console ready
rudyos> httpd: served GET request
```

The kernel HTTP dashboard still answers `HTTP/1.1 200 OK` and
`/api/status` reports `{"ok":true,"version":"0.3.0",...}` after those runs.

## What this proves / what it does not

Proven: the real, unmodified Alpine busybox binary is loaded from disk, parsed,
mapped, given a Linux initial stack, enters ring 3 at `0x401eb9`, performs its
musl startup (`arch_prctl` TLS, `brk`, `mmap`, signal masks, `uname`), and its
applets produce real output on the RudyOS console. User-mode faults are
confined to the user task and the OS survives.

**RESOLVED (2026-12-06) — root cause found and fixed.** The syscall return
values really were correct in the kernel, but `kernel/syscall_entry.S` executed
`movw $0x23, %ax` *after* `popq %rax` to reload the user data selectors,
clobbering the syscall return value with `0x23` (35) on every SYSCALL return.
That single bug explained every symptom: `getpid()` printed 35, `write()` and
`writev()` returned 35, and musl's stdio loop advanced the buffer by 35 bytes
instead of the real count and then went negative. Fix: DS/ES are set to the user
selectors *before* the register pops, so the redundant post-pop segment reload
was deleted; RAX now reaches userspace intact.

Verified serial transcript after the fix (same build as the artifacts below):

```
[user] exec /apps/hello entry=0x400000
Hello from a static Linux ELF on RudyOS!
pid: 1                          <-- was 35 before the fix
[user] exited code=0
writev_ret r=0x1e               <-- 30 = correct 20+10 writev return
[user] exited code=0
musl static printf works: 42
[user] exited code=0
musl direct write works
[user] exited code=0
musl unbuffered printf works
[user] exited code=0
demo        : busybox uname exit=0
Hello from Alpine busybox on RudyOS!
demo        : busybox echo exit=0
```

The real Alpine busybox `uname -a` and `echo` applets now **run and exit
cleanly (status 0) in ring 3**.

The same build also runs **`busybox ls /` and `busybox ls /apps`** cleanly
(status 0) through a small VFS layer added for this milestone:

```
demo        : busybox ls / exit=0
apps
bin
demo        : busybox ls /apps exit=0
capp
hello
musl_printf
musl_ret
musl_unbuf
musl_write
```

Implementation: `getdents64(217)`, legacy `stat(4)`/`lstat(6)` and relative
`newfstatat` resolution over a synthetic directory tree built from the flat
ramfs (`/` -> apps, bin; `/apps` and `/bin` -> their files), with a single
directory descriptor carrying the read cursor. The first dirent layout bug was
an off-by-3 `d_reclen` (16 instead of 19 bytes of header), which truncated the
next name and made `lstat("/apps/hello")` fail; the correct
`(19 + namelen + 7) & ~7` layout fixed it. The Linux-vs-RudyOS comparison below is kept as
the diagnostic trail that led to the fix.

Artifacts: [`boot-serial.log`](evidence/boot-serial.log),
[`desktop.png`](evidence/desktop.png),
[`dashboard.html`](evidence/dashboard.html),
[`http-headers.txt`](evidence/http-headers.txt),
[`api-status.json`](evidence/api-status.json).

# v0.2 — ring 3, static Linux ELF, ramfs

## Build

```powershell
powershell -File os\tools\rebuild.ps1
```

```
== [1/4] kernel
== [1b/4] userland demos
   hello.elf: 4,560 bytes (ET_EXEC, entry 0x400000)
   capp.elf : 4,688 bytes (ET_EXEC, entry 0x400000)
   kernel.bin: 47,812 bytes (94 sectors)
== [4/4] disk image
   rudyos.img: 1,048,576 bytes
```

The two demo binaries are real static x86-64 Linux executables (`-nostdlib`,
no interpreter, single RX `PT_LOAD` at `0x400000`). They were executed
natively on Linux first:

```
$ ./hello.elf
Hello from a static Linux ELF on RudyOS!
pid: 569
$ ./capp.elf
C app on RudyOS: static ELF, no libc.
capp pid: 608
```

The exact same bytes are embedded in the kernel image and installed into ramfs
as `/apps/hello` and `/apps/capp`.

## Boot + ring-3 execution (serial log)

```
RudyOS 0.2.0 (from-scratch x86_64 kernel)
framebuffer : 1920x1080 32bpp pitch=7680 at 0xfd000000
interrupts  : enabled (PIT 100Hz)
userland    : ring 3 + int 0x80 syscalls (/apps/hello, 4560 bytes)
network     : 10.0.2.15 (mac 52:54:00:12:34:56)
mouse       : PS/2 detected
desktop     : framebuffer UI online
[user] exec /apps/hello entry=0x400000
Hello from a static Linux ELF on RudyOS!
pid: 35
[user] exited code=0
demo        : /apps/hello exit=0
[user] exec /apps/capp entry=0x400000
C app on RudyOS: static ELF, no libc.
capp pid: 35
[user] exited code=0
demo        : /apps/capp exit=0
xterm-style console ready
rudyos> httpd: served GET request
httpd: served GET request
```

Note: `pid: 35` is the pre-fix value recorded during v0.2 bring-up; the
syscall-return fix described above made it `pid: 1`. The v0.2-era log is
reproduced in this block — the linked
[`boot-serial.log`](evidence/boot-serial.log) is the current v0.3.0 transcript.

Implementation facts behind those lines:

* GDT selectors: kernel code `0x08`, kernel data `0x10`, user code `0x18|3`,
  user data `0x20|3`, TSS `0x28`; `TSS.RSP0` points at a 16 KiB kernel stack.
* Ring-3 entry uses `iretq` frames (user CS `0x1B`, SS `0x23`, RFLAGS `0x202`).
* Two syscall entry paths are installed: a DPL-3 `int 0x80` gate and the native
  x86-64 `syscall` instruction (EFER.SCE=1, STAR/LSTAR/FMASK programmed,
  `kernel/syscall_entry.S`). Linux binaries use the latter.
* Syscalls implemented: `write(1)`, `read(0)`, `open(2)`, `close(3)`,
  `getpid(39)`, `exit(60)`; `brk(12)`/`mmap(9)` return ENOSYS.
* `elf_exec` validates ELF64/ET_EXEC/x86-64, copies `PT_LOAD` segments to the
  identity-mapped user window, zeroes `.bss`, marks 2 MiB pages U/S at every
  paging level (PML4[0], PDPT, PD), builds the initial stack, and resumes the
  kernel through a saved RSP/RIP when the program exits.
* ramfs: 16 files / 16 fds, 512 KiB arena placed **NOLOAD at 1 MiB** (above the
  0x90000 boot stack and the 0xA0000 VGA hole) so the flat kernel binary does
  not grow by the arena size.
* The demo runs automatically on boot so the evidence needs no keyboard input;
  the same programs are runnable interactively with `run /apps/hello`.

## HTTP dashboard (v0.2-era response; the current artifacts carry 0.3.0)

```
HTTP/1.1 200 OK
Content-Type: text/html; charset=utf-8
Content-Length: 4472
Connection: close
Server: RudyOS/0.2.0
Cache-Control: no-store
```

```json
{"ok":true,"version":"0.2.0","uptime":"0 d 00:00:19","rx":17,"tx":16,"http":1,"mem_mb":255,"net":"10.0.2.15"}
```

[`dashboard.html`](evidence/dashboard.html),
[`http-headers.txt`](evidence/http-headers.txt),
[`api-status.json`](evidence/api-status.json) are the current v0.3.0 files: same
headers with `Server: RudyOS/0.3.0` and `"version":"0.3.0"`, same 4,472-byte
dashboard. Host→guest path: curl → QEMU user-net host forward → e1000 RX ring →
ARP/IPv4/TCP → HTTP handler → e1000 TX ring.

## Desktop

[`desktop.png`](evidence/desktop.png) is the QEMU screendump from the current
v0.3.0 run (captured 2026-12-07 05:13); the console panel shows the ring-3 demo
output. Sanity check (`python os/tools/regionqa.py os/docs/evidence/desktop.png`,
2026-12-07, Python 3.14):

```
top bar        bright=  1129/ 69120   1.63%
logo text      bright=   615/  5192  11.85%
status pill    bright=   195/  7488   2.60%
system card    bright=  2270/106890   2.12%
memory card    bright=  4002/ 53340   7.50%
network card   bright=  1348/ 51450   2.62%
services card  bright=  2451/230068   1.07%
console card   bright=  3061/368448   0.83%
bottom bar     bright=  1243/ 46080   2.70%
```

## Bugs found and fixed during v0.2 bring-up

| Symptom | Root cause | Fix |
|---|---|---|
| Ring-3 `#PF` on every user access | `user_map` set U/S only on the PD entry; PML4/PDPT stayed supervisor (all levels must allow user access) | set U/S on PML4[0], the PDPT entry and the PD entry |
| Every syscall arrived as number `0x10` | SYSCALL entry loaded `AX=0x10` (kernel data selector) **before** saving the user's RAX | push GPRs first, then load segment registers |
| `syscall` instruction raised `#UD` | EFER.SCE not enabled | enable SCE, program STAR/LSTAR/FMASK, add `syscall_entry.S` |
| After exit, the demo re-ran forever | GCC deleted/aliased the `&&resume` block because `enter_user` was `noreturn`; stored RIP pointed into the entry path | declare `enter_user` as returning and force a distinct fall-through block (see elf.c comment); verified stored RIP = post-call address |
| User stack writes vanished | `USER_STACK_TOP` was 0x7FF00000 (2 GiB) but QEMU had 256 MB of RAM | stack moved to 0x07F00000 (127 MiB), inside backed RAM |
| ramfs arena overlapped boot stack / VGA hole | 512 KiB `.bss` array pushed `__bss_end` to ~0xC6000 | linker places `.ramfs_arena` NOLOAD at 1 MiB; kernel stays 47.8 KB |

## Artifact hashes (SHA-256, current artifacts)

```
053672EA61F236890AB2037E9B179EFC92C2C1B00FAA2AE24FF66EA92616B6CD  api-status.json
64A55F50DE6625F03D6F76F67EF676F8820C32A1542D8FACEFBC5CFF77189A59  boot-serial.log
33FFB51F35992F7F75E33DCE7D2B17504D73741AD0C374156CCD18B0060456A2  dashboard.html
A567995B08F8E47F84C771956EFCC235C6455220AB8F4723DAE5FEA6F5A3F36C  desktop.png
85DBE135007E71A3AC90B3FB2D480B1EB13B89184816F711AF695561CADFF824  http-headers.txt
```

Recomputed on 2026-12-07 with `sha256sum os/docs/evidence/*`: the
`boot-serial.log` row was refreshed because the v0.3.0 run regenerated that log;
the other four match the earlier table.

## What v0.2 still does not prove

This is the v0.2 record. v0.3.0 changed some of it (a much broader syscall
layer, disk-loaded binaries, user-fault containment — see the v0.3.0 section at
the top); the process-model limits below are unchanged.

* Only one user task at a time; there is no scheduler, no preemption between
  user tasks, no `fork`/`execve` and no address-space isolation between tasks
  (the kernel is suspended while the user program runs).
* No `mmap`/`brk`, no filesystem writes, no dynamic linking (`ld.so`), no
  signals, no threads. Real glibc binaries will not run yet.
* No physical-hardware boot, no UEFI, no SMP, no ACPI power management.
* No Linux/Windows/Android application support beyond the static-ELF demo; see
  [APP-COMPAT-ROADMAP.md](APP-COMPAT-ROADMAP.md).

# v0.1 — verified baseline (framebuffer, network, HTTP)

v0.1 established the boot chain (custom MBR + real-mode stage 2, VBE mode
selection, E820, 4 GiB identity paging, long mode), the framebuffer desktop,
the e1000 driver, the ARP/IPv4/ICMP/TCP stack and the kernel HTTP dashboard.
The v0.1 serial log, dashboard and screenshot were superseded by the v0.2
artifacts above, which in turn were superseded by the v0.3.0 artifacts at the
top of this file; the v0.1 implementation notes live in
[ARCHITECTURE.md](ARCHITECTURE.md) and the v0.1 record in git history.
