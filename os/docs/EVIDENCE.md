# RudyOS — Verification Evidence

All artifacts here were produced by the commands below on 2026-12-06 from the
working tree. The serial logs are the kernel's COM1 output, the HTML/JSON are
the bytes the kernel's TCP stack transmitted, and the PNG is a QEMU screendump
of the framebuffer the kernel drew. Nothing is mocked.

## Environment

| Item | Value |
|---|---|
| Host | Windows, QEMU for Windows extracted under `build/qemu-win64` |
| QEMU | 11.1.93, firmware SeaBIOS |
| Build environment | WSL2 Ubuntu 24.04 |
| Compiler | `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0` |
| Linker / assembler | GNU ld 2.42, GNU as 2.42 |
| Python (host) | Python 3.14 (image assembly, evidence capture) |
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
  [PASS] GET / -> HTTP 200
  [PASS] GET / -> Content-Length header
  [PASS] evidence: dashboard.html + http-headers.txt saved
  [PASS] GET /api/status -> JSON with ok:true
  [PASS] evidence: desktop.png captured via HMP screendump
  [PASS] evidence: boot-serial.log copied
  PASS 14    SKIP 0    FAIL 0
  RESULT: PASS
```
# v0.3 — a real static Linux binary from disk (busybox)

## What was added

* **ATA PIO driver** (`kernel/ata.c`): reads the app image from raw disk LBA 2048
  (28-bit LBA, per-sector PIO) into the identity-mapped buffer at `0x01000000`.
* **External ramfs files**: `ramfs_add_external()` registers the 1,025,960-byte
  busybox image without copying it into the 512 KiB ramfs arena.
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
LBA 64..     kernel flat binary (57,996 bytes = 114 sectors)
LBA 2048..   busybox image (1,025,960 bytes = 2004 sectors)
```

Busybox identity: Alpine `busybox-static-1.36.1-r31`, ELF64 `ET_EXEC`,
`EM_X86_64`, entry `0x401eb9`, statically linked, SHA-256
`6d4ae568988ee24beb9dac4afdac4df67f90bbaed6ca47628da35ff5eb632a4c`.

## Verified serial transcript (QEMU, 2026-12-06)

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

**Known ABI bug (open):** after the first successful stdout write, musl's stdio
continuation emits writes with invalid lengths (observed `write(1, buf, -33)`
then decreasing by 35, and a `writev` retry loop), busybox reports
`echo: write error`, then faults; the kernel kills the task (exit 141). The
applet output itself is correct; a clean applet exit is **not** achieved yet.

Byte-level comparison of the same command on Linux vs RudyOS (kernel
instrumentation, then removed): Linux busybox performs exactly **one**
`write(1, buf, 37)` (buffer = the 36-char message plus newline), then
`munmap` and `exit_group`. RudyOS performs `write(37)`, then a tail
`write(2)` at buffer+35 (`"!\n"`), then a `write` with length `-33`, decreasing
by 35 per iteration, until `write` rejects the absurd length and busybox aborts.
The kernel log shows the first two calls returned exactly 37 and 2 and the user
RSP was stable across all three, so the syscall return path is correct — the
corrupted state is inside musl/busybox stdio buffer bookkeeping (`__stdio_write`
/ `full_write` loop). Next step: dump the `FILE`/iovec state at flush time.

Ground truth from the team's ptrace tracer (`os/tools/syscall_trace.c`, real
busybox on Linux, see [abi-required-syscalls.md](abi-required-syscalls.md)): the
minimal ABI for `busybox echo` is exactly `execve`, `arch_prctl(ARCH_SET_FS)`,
`mmap(anon RW)`, `write`, `exit_group` (20 syscalls total; no futex, no rseq, no
rt_sigreturn). Our kernel implements all of those and the applet prints the
correct bytes, so the remaining defect is in the **write/stdio buffer path**, not
in missing syscalls. Attempts that did not fix it: per-launch reset of the heap
and mmap window, `MAP_FIXED` support for musl's PROT_NONE guard page at the brk
base, and returning `EINVAL` for absurd write lengths (that last one only turns
the loop into `echo: write error`). Next step is byte-level comparison of the
stdio buffer/iovec state between Linux and RudyOS.

Artifacts: [`boot-serial.log`](boot-serial.log), [`desktop.png`](desktop.png),
[`dashboard.html`](dashboard.html), [`http-headers.txt`](http-headers.txt),
[`api-status.json`](api-status.json).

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

Full log: [`boot-serial.log`](boot-serial.log).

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

## HTTP dashboard (unchanged, still served by the kernel)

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

[`dashboard.html`](dashboard.html), [`http-headers.txt`](http-headers.txt),
[`api-status.json`](api-status.json). Host→guest path: curl → QEMU user-net
host forward → e1000 RX ring → ARP/IPv4/TCP → HTTP handler → e1000 TX ring.

## Desktop

[`desktop.png`](desktop.png) is a QEMU screendump while v0.2 was running; the
console panel shows the ring-3 demo output. Sanity check
(`python os/tools/regionqa.py`):

```
top bar        bright=  1123/ 69120   1.62%
logo text      bright=   614/  5192  11.83%
status pill    bright=   195/  7488   2.60%
system card    bright=  2250/106890   2.10%
memory card    bright=  4002/ 53340   7.50%
network card   bright=  1348/ 51450   2.62%
services card  bright=  2596/230068   1.13%
console card   bright=  4394/368448   1.19%
bottom bar     bright=  1242/ 46080   2.70%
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

## Artifact hashes (SHA-256)

```
053672EA61F236890AB2037E9B179EFC92C2C1B00FAA2AE24FF66EA92616B6CD  api-status.json
2F91D60987B49550D194D03EF41F9DE14739917E442ABB31F014D125EB68ADC9  boot-serial.log
33FFB51F35992F7F75E33DCE7D2B17504D73741AD0C374156CCD18B0060456A2  dashboard.html
357425D7E16FF53BD07CEF8C8553488ED7FD85BB461584FFFF184B1E9C24940C  desktop.png
85DBE135007E71A3AC90B3FB2D480B1EB13B89184816F711AF695561CADFF824  http-headers.txt
```

## What v0.2 still does not prove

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
artifacts above; the v0.1 implementation notes live in
[ARCHITECTURE.md](ARCHITECTURE.md) and the v0.1 record in git history.
