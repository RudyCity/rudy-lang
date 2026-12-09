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
  [PASS] ring-3 marker: demo        : busybox sh pipeline exit=0
  [PASS] ring-3 marker: hi
  [PASS] ring-3 marker: demo        : busybox sh chain exit=0
  [PASS] ring-3 marker: chain-ok
  [PASS] ext2 marker: ext2        : mounted at LBA 4096
  [PASS] ext2 marker: Hello from the ext2 volume on RudyOS!
  [PASS] ext2 marker: /docs/readme.txt
  [PASS] disk marker: disk        : wrote scratch LBA
  [PASS] disk marker: write+flush OK
  [PASS] rfs marker: rfs         : mounted at LBA 6144
  [PASS] rfs marker: rfs-data
  [PASS] rfs marker: hello.txt
  [PASS] rfs marker: demo        : busybox sh rfs exit=0
  [PASS] GET / -> HTTP 200
  [PASS] GET / -> Content-Length header
  [PASS] evidence: dashboard.html + http-headers.txt saved
  [PASS] GET /api/status -> JSON with ok:true
  [PASS] evidence: desktop.png captured via HMP screendump
  [PASS] evidence: boot-serial.log copied from os/build/serial.log
  PASS 37    SKIP 0    FAIL 0
  RESULT: PASS
```

# v0.4 — process model: fork, execve, wait4, pipes (new)

Verified 2026-12-07 in QEMU with `powershell -NoProfile -ExecutionPolicy Bypass
-File os\tools\e2e.ps1` (PASS 22 / SKIP 0 / FAIL 0).

The kernel now gives every user program its own address space and runs a
cooperative round-robin scheduler. `fork()` copies the user pages into a fresh
page space, `clone(CLONE_VM)`/`vfork()` share it and block the parent, `execve()`
swaps in a new image, `wait4()` reaps the child, and `pipe2()`/`dup2()` carry the
data between them. The boot demo drives busybox's own shell through that path:

```
[user] exec /bin/busybox entry=0x401eb9 (pid 14 cr3=c00000)
[proc] fork pid 14 -> 15
[proc] fork pid 14 -> 16
hi
[user] execve /bin/busybox entry=0x401eb9 (pid 16 cr3=c12000)
[user] exited code=0
demo        : busybox sh pipeline exit=0
[user] exec /bin/busybox entry=0x401eb9 (pid 17 cr3=c00000)
[proc] fork pid 17 -> 18
[user] execve /bin/busybox entry=0x401eb9 (pid 18 cr3=c0c000)
Linux
chain-ok
[user] exited code=0
demo        : busybox sh chain exit=0
rudyos>
```

The exact commands are `busybox sh -c 'echo hi | cat'` and `busybox sh -c
'uname -s && echo chain-ok'`. `/bin/<applet>` names that are not real ramfs files
are aliases of the single busybox binary (stat + execve redirection), which is
what lets ash's PATH search find `cat`/`uname`.

Kernel `kernel.bin`: **340,132 bytes** (665 sectors, padded 340,480), still under
the 448 KiB boot limit. e2e grew from 18 to **27 checks** (pipeline exit
the `hi` byte that travelled through the pipe, the chain exit status and
`chain-ok`).

What this milestone does **not** prove: preemption of CPU-bound user tasks (the
scheduler is cooperative), SIGCHLD delivery (signal handlers are still stubs),
a writable filesystem, `/proc` beyond `self/exe`, or any Windows/Android app.

# v0.4 storage — real ext2 volume read from disk (new)

Verified 2026-12-07 with `os/tools/e2e.ps1` (PASS 25 / SKIP 0 / FAIL 0).

The build now writes a 1 MiB ext2 volume (`mke2fs -t ext2 -b 1024 -I 128 -O
^has_journal,^resize_inode,^dir_index -d os/build/ext2root`, deterministic UUID
and timestamps) and appends it to the disk image at LBA 4096. The kernel mounts
it through the ATA PIO sector reader and reads real on-disk metadata, directory
entries and file contents — no ramfs shortcut involved:

```
ext2        : mounted at LBA 4096: 1024 blocks x 1024 bytes, 128 inodes
[ext2] entry: lost+found
[ext2] entry: docs
[ext2] entry: hello.txt
ext2        : /hello.txt 38 bytes: Hello from the ext2 volume on RudyOS!
ext2        : /docs/readme.txt: RudyOS ext2 rootfs - docs/readme.txt
ext2        : 3 root entries readable (read-only)
```

Disk layout is now **3 MiB**: boot sector, stage 2, kernel at LBA 64 (340,996
bytes = 667 sectors, padded to 341,504), busybox at LBA 2048 (2,004 sectors),
ext2 volume at LBA 4096 (2,048 sectors = 1 MiB). `kernel.bin` stays under the
448 KiB boot limit.

What this does **not** prove yet: ext2 is mounted read-only. There is no write
path, no file creation/deletion, no journal replay, no FAT, and `/bin/<applet>`
names are still kernel aliases rather than files on the ext2 volume. The driver
also scans directories linearly (`^dir_index`), does not follow symlinks and has
no triple-indirect/extents support — see `docs/STORAGE.md` for the next steps.

# v0.6 — CPUID probe, SVM guest and emulated UART (new)

Verified 2026-12-07 in QEMU with `-cpu max` (TCG, AMD SVM exposed). The kernel
executes CPUID at boot and, when SVM is present, builds a VMCB and runs a guest
that writes to an emulated UART:

```
vmm         : cpu AuthenticAMD family 6 model 6 stepping 3
vmm         : vmx=no svm=yes nx=yes apic=yes feature_control=unlocked (outside-smx=no inside-smx=no)
vmm         : guest uart (22 io exits): hello from guest uart
vmm         : npt SKIP (TCG SVM nested paging: nested-page-fault exit=400 info1=7)
vmm         : vmrun ok, guest exit=81 (vmmcall)
vmm         : selftest PASS (svm vmrun/vmmcall round trip)
```

The NPT probe builds a 4-level table that redirects GPA 2..4 MiB to a 2 MiB host
frame and a guest stub that writes `0x12345678` to GPA `0x300000`. On this QEMU
TCG build the NPT-enabled entry exits `SVM_EXIT_NPF (0x400)` before executing, so
H3 is reported as SKIP (host survives, UART guest keeps working); verifying NPT
needs bare metal or a KVM host. This run was measured on an isolated worktree at
commit `35e0a71` plus the H3 files, because the main tree was mid-refactor in the
parallel v0.7 work at the time.

The five v0.6 checks (2 probe + 3 SVM) pass in the e2e harness. A full-tree run at
the time of this commit reports 37 PASS / 5 FAIL: all five failures are unrelated
v0.7 work in flight (`[fork] no task slot` breaks the busybox shell pipelines and
the RFS demo), not the VMM path — the guest still enters and exits correctly and
the HTTP server still answers in that same boot.

What this proves: the CPUID feature leaves and VMX capability MSRs are read
correctly; EFER.SVME and `VM_HSAVE_PA` are programmed; VMRUN enters a 32-bit
protected-mode guest at a known physical page; the I/O permission bitmap traps
port `0x3F8`, so each guest `out %al,%dx` exits as `SVM_EXIT_IOIO (0x7B)` and the
host drains the byte into the console; the final `VMMCALL` exits with `0x81`;
host state is reloaded and the kernel continues (ring-3 demos and HTTP still
run). QEMU's TCG SVM only reloads RAX/RSP/RIP on VMRUN, so the demo re-enters the
guest per byte rather than resuming a guest loop; the VMCB carries the full
context that real hardware would reload.

What this does **not** prove: any real guest OS. There is no EPT/NPT (guest
physical = host physical, one page), no guest RAM allocation beyond that page, no
guest input/disk/network/display, no ACPI tables, no interrupt injection, no FPU
isolation, and no Intel VMX path. QEMU's TCG model rejects VMX (`TCG doesn't
support requested feature: CPUID.01H:ECX.vmx`), so the VMCS code remains
unbuilt. See [`KVM-PLAN.md`](KVM-PLAN.md) §0 and §7.

The e2e harness boots with `-cpu max`; the probe markers are asserted always and
the three SVM guest markers (UART message, `VMMCALL` exit, selftest PASS) are
asserted when `svm=yes` (SKIP otherwise).

# v0.5 — real signal delivery: rt_sigaction, kill, rt_sigreturn, SIGCHLD (new)

Verified 2026-12-07 with `os/tools/e2e.ps1` (**PASS 33 / SKIP 0 / FAIL 0** at the
time of the v0.5 run; 42/42 after the v0.6 checks were added), which
now asserts the whole signal path plus a negative check.

The kernel stores the handler a musl binary installs with `rt_sigaction` (Linux
x86-64 layout `{handler, flags, restorer, mask}`), queues signals from `kill`
and from a child's exit (SIGCHLD), and on the next syscall return builds a
440-byte Linux `rt_sigframe` on the user stack. The handler runs in ring 3 and
`rt_sigreturn` restores the interrupted context through the user-supplied
`SA_RESTORER` (musl's `__restore_rt`). Serial transcript:

```
[user] exec /bin/busybox entry=0x401eb9 (pid 19 cr3=c00000)
trap-ok
after-trap
[user] exited code=0
demo        : busybox sh trap exit=0
[user] exec /bin/busybox entry=0x401eb9 (pid 20 cr3=c00000)
[sig] pid 20 terminated by signal 15
[user] exited code=143
demo        : busybox sh sigterm exit=143
```

What this proves:

* `busybox sh -c "trap 'echo trap-ok' TERM; kill -TERM $$; echo after-trap"`
  installs a SIGTERM handler, sends the signal to itself, takes the handler in
  ring 3, returns through `rt_sigreturn`, and continues with the next command —
  exit status 0.
* Without a handler, the default SIGTERM disposition terminates the process
  (`143 = 128 + 15`) and the following `echo not-reached` never runs; e2e asserts
  the absence of that string.
* SIGCHLD is queued in the parent when a child exits, which the shell's own
  handler path exercises during the pipeline demos.

`kernel.bin` is **344,100 bytes** (673 sectors, padded to 344,576), still under
the 448 KiB boot limit.

What this does **not** prove: `EINTR` on blocking syscalls (delivery waits for
the syscall to return), job-control stop/continue, `SA_ONSTACK` delivery,
per-handler `sa_mask`, or sender `si_pid`. Signals are delivered once per syscall
return. See [`V0.5-PLAN.md`](V0.5-PLAN.md) for the milestone and its limits.

# v0.4 writable disk — persistent scratch sector (new)

Verified 2026-12-07 by booting the same, un-rebuilt disk image twice with
`os/tools/boot.ps1` and reading the serial logs. The build reserves 8 sectors
right after the ext2 volume (LBA 6144) and pads the image to 4 MiB; the kernel
reads that sector at boot, prints what the previous boot wrote, then writes a
magic word plus an incremented counter back with ATA WRITE SECTORS + FLUSH
CACHE:

```
boot N:    disk        : scratch persisted across boot: counter 2, seen 2 boots
           disk        : wrote scratch LBA 6144, write+flush OK (counter 3)
boot N+1:  disk        : scratch persisted across boot: counter 3, seen 3 boots
           disk        : wrote scratch LBA 6144, write+flush OK (counter 4)
```

That is a real disk write surviving a reboot: the second boot read the first
boot's data through the ATA read path, so the write path and the on-disk medium
both work. `e2e.ps1`/`e2e-linux.sh` assert the write-path markers (2 new checks;
27 in the committed harness).

What this does **not** prove: ext2 itself is still mounted read-only — the write
path is proven on a reserved raw sector, not through the filesystem. There is no
file creation, no inode/bitmap update, no journaling and no FAT support yet;
`docs/STORAGE.md` lays out the remaining writable-filesystem work.
# v0.4 writable filesystem - RFS through the Linux VFS (new)

Verified 2026-12-07 with `os/tools/e2e.ps1` (PASS 37 / SKIP 0 / FAIL 0,
including 4 RFS checks).

`kernel/rfs.c` is a small writable filesystem on the 1 MiB area at LBA 6144
(superblock, 32-entry directory table, sector-granular append-only data area,
and the last sector kept for the boot-counter proof). It is exposed to user
space as `/disk`, so ordinary Linux file calls work:

```
busybox sh -c 'echo rfs-data > /disk/hello.txt; cat /disk/hello.txt; ls /disk'
  rfs         : mounted at LBA 6144 (2048 sectors), 0 files
  rfs-data
  hello.txt
  demo        : busybox sh rfs exit=0
```

On the next boot the same disk image mounts with `1 files`, i.e. the directory
entry and data persisted. The file was created through open(O_CREAT|O_TRUNC),
written with write(2) (after `dup2` of the redirect target onto fd 1), read back
with read(2), listed with getdents64 and stat'ed by `ls`.

What this does **not** prove: RFS is not a general-purpose filesystem - flat
namespace, 32 files, append-only allocation (unlink does not reclaim sectors), no
permissions, no crash consistency/fsck. ext2 remains mounted read-only; FAT is
not implemented. See docs/STORAGE.md for the remaining work.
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
5337142282F7BB657B078ACA129A92523F7D42EA223F967AD5AE9290E8F88393  api-status.json
90CA39D2CDC2726EC4C0704091781844695DF6AF6380178C883C3E7E9D94BDD0  boot-serial.log
5F4F7CBFC26E5068277DF03B31FB141A63832D735C52F23B6AD22F375DF8CD7  dashboard.html
8174E7D991E3CF95711F5502A3CA4F9BDF208A746473E134804577C7E1BE7252  desktop.png
85DBE135007E71A3AC90B3FB2D480B1EB13B89184816F711AF695561CADFF824  http-headers.txt
```

Recomputed on 2026-12-07 with `sha256sum os/docs/evidence/*` after the v0.6
e2e run (42/42, which regenerates api-status/boot-serial/dashboard/desktop).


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


# v0.4/track-3 milestone - a .rdy program runs on RudyOS (new)

Verified 2026-12-07 with `os/tools/e2e.ps1`: **PASS 103 / SKIP 1 / FAIL 0**,
including the four new static-Rudy checks. The serial log of that run shows the
5,182,144-byte static musl Rudy interpreter loaded from disk (LBA 8192), exec'd in
ring 3 and running the embedded `/apps/hello.rdy`:

```
apps        : /bin/rudy (5182464 bytes from disk)
[user] exec /bin/rudy entry=0x4024a9 (pid 23 cr3=c00000)
2
hello from static rudy
[user] exited code=0
demo        : rudy static script exit=0
```

How it became possible: the kernel now reaches physical frames/page tables
through a supervisor alias window at 2 GiB (`paging_map_phys`, static PD, no
allocation) instead of the identity map, and `.bss` was moved from the legacy
VGA hole to 1 MiB (ramfs arena to 1.25 MiB). Details in `PAGING-ALIAS.md` and
`RUDY-ON-RUDYOS.md`.

Scope of the claim: the script uses only `print` and arithmetic; imports,
threads, sockets and filesystem access are still unimplemented gaps.


# Track-3 R2 - .rdy on the writable RFS with file I/O (new)

Verified 2026-12-07 with `os/tools/e2e.ps1`: **PASS 103 / SKIP 1 / FAIL 0**.
The kernel seeds `/disk/rudy_demo.rdy` through the RFS API, then runs it with the
static interpreter. The script writes and reads a file on `/disk` itself:

```
[user] exec /bin/rudy entry=0x4024a9 (pid 24 cr3=c04000)
written-by-rudy
rdy-io-ok
demo        : rudy rfs script exit=0
```

e2e asserts `demo : rudy rfs script exit=0`, `written-by-rudy`, `rdy-io-ok`.
This is the R2 scope: file I/O on the kernel's writable filesystem. Imports,
threads, sockets and a real POSIX-ish environment remain unimplemented.


# ext2 mounted read-only at /ext2 + .rdy from ext2 (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0. The ext2
volume is now a VFS mount (/ext2), so busybox and the static Rudy runtime can use
it directly:

```
ext2        : /ext2 mounted read-only for the VFS
demo        : busybox ls /ext2 exit=0
demo        : busybox cat /ext2/hello.txt exit=0   -> Hello from the ext2 volume on RudyOS!
[user] exec /bin/rudy entry=0x4024a9 (pid 27 cr3=c00000)
ext2-rdy-ok
Hello from the ext2 volume on RudyOS!
demo        : rudy ext2 script exit=0
```

sendfile(2) is implemented (bounded read/write loop) so cat does not trip over an
unknown syscall. Writes to /ext2 return EROFS. Limits: single ext2 mount, linear
directory scan, no symlinks/extents/triple-indirect, no ext2 writes.


# Track-3 R3 - sibling-module import from the writable disk (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0. Two files
live on the RFS volume; main.rdy imports lib.rdy relative to itself:

```
[user] exec /bin/rudy entry=0x4024a9 (pid 27 cr3=c00000)
41
5
rdy-import-ok
demo        : rudy import script exit=0
```

That exercises Rudy's module loader (path resolution + open/read/stat through
the VFS + module execution/binding) on RudyOS.

# Track-3 R4 - runtime breadth incl. os.listdir over the VFS (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.
/disk/breadth.rdy exercises comprehensions, sum, f-strings, exceptions,
json.dumps, math.sqrt, sorted and os.listdir('/ext2'):

```
[user] exec /bin/rudy entry=0x4024a9 (pid 27 cr3=c00000)
[0, 1, 4, 9, 16]
sum 30
fmt-ok 0
caught-ok
{"ok": true, "n": 42}
sqrt 4.0
['a', 'b', 'c']
listdir ['demo.rdy', 'docs', 'hello.txt', 'lost+found']
rdy-breadth-ok
demo        : rudy breadth script exit=0
```

The listdir line proves Rudy's os module enumerates the read-only ext2 volume
through the kernel getdents64 VFS layer.

# Read-only FAT12 mounted at /fat (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
fat         : /fat mounted read-only for the VFS
demo        : busybox ls /fat exit=0             -> DEMO.RDY, HELLO.TXT
demo        : busybox cat /fat/HELLO.TXT exit=0  -> Hello from the FAT12 volume on RudyOS!
[user] exec /bin/rudy entry=0x4024a9 (pid 31 cr3=c00000)
fat-rdy-ok
Hello from the FAT12 volume on RudyOS!
demo        : rudy fat script exit=0
```

The 1.44 MB FAT12 image is generated by os/tools/make_fat12.py at build time and
placed at LBA 18432. Kernel driver: kernel/fat.c (BPB parse, FAT12 12-bit chain,
root directory scan, 8.3 lookup). Writes to /fat return EROFS; no subdirectories
and no long names.


# ext2 in-place write, e2fsck-clean (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.
The kernel rewrites an existing ext2 file (/write.txt) in place:

```
ext2 write  : /write.txt updated in place
ext2        : /hello.txt 38 bytes: Hello from the ext2 volume on RudyOS!
demo        : busybox cat /ext2/write.txt exit=0   -> modified by RudyOS ext2 write!
```

The write updates one direct data block plus the inode size and touches no
bitmaps or directory entries. Independent verification: after the booted image
was written, the ext2 partition was extracted and `e2fsck -fn` reported

```
RUDYOS: 16/128 files (0.0% non-contiguous), 39/1024 blocks
e2fsck exit status 0
```

so the filesystem is consistent after the write. Limits: no create/delete or
allocation yet (see STORAGE.md).


# H5 - guest console echo (IN+OUT round trip) (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest uart (22 io exits): hello from guest uart
vmm         : guest echo R (in/out round trip, vmcb rax=52)
vmm         : npt SKIP (TCG SVM nested paging: nested-page-fault exit=400 info1=7)
vmm         : vmrun ok, guest exit=81 (vmmcall)
vmm         : selftest PASS (svm vmrun/vmmcall round trip)
```

The guest executes IN on 0x3F8 (host supplies 'R'), then OUT the same byte
(VMCB RAX=0x52), so both directions of guest port I/O are virtualized. Still
missing for a real Windows/Android guest: full guest context restore under TCG,
nested paging (SKIPs under TCG), and a device model (IDE/ATAPI, VGA, ACPI/BIOS).


# H7 - guest shutdown path (HLT intercept) (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest hlt exit=78 (shutdown intercepted)
vmm         : guest uart (22 io exits): hello from guest uart
vmm         : guest echo R (in/out round trip, vmcb rax=52)
vmm         : selftest PASS (svm vmrun/vmmcall round trip)
```

The HLT intercept makes the guest's shutdown request visible to the host (SVM
exit 0x78). A previous attempt to use the legacy 0xB8000 text buffer as a device
did not work under QEMU std-VGA's VBE graphics mode and was removed; see
docs/KVM-PLAN.md H6/H7. Still missing for Windows/Android: full guest context
restore under TCG, nested paging, and a real device model (IDE/ATAPI, VBE
framebuffer, ACPI/BIOS).


# H8 - emulated 8259 PIC behind the IOIO intercepts (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest hlt exit=78 (shutdown intercepted)
vmm         : guest pic icw1=11 mask read=ff (device model ok)
vmm         : guest echo R (in/out round trip, vmcb rax=52)
vmm         : selftest PASS (svm vmrun/vmmcall round trip)
```

The guest writes ICW1 to port 0x20 and reads the mask back from 0x21; the host
emulates both intercepts and verifies the guest saw 0xFF. First real device
beyond the UART; next: PIT + interrupt injection, VBE framebuffer aperture.


# H9 - a real guest program (loop + memory store + VMMCALL) (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest compute sum=45 exit=81 (guest program ok)
vmm         : guest pic icw1=11 mask read=ff (device model ok)
vmm         : selftest PASS (svm vmrun/vmmcall round trip)
```

The guest executes a ten-iteration 32-bit loop in one VMRUN, computes sum(0..9) in
registers, stores 45 into host memory (paging off => guest-physical ==
host-physical) and exits with VMMCALL. The host checks both the exit code and the
memory value. Remaining for a real guest OS: interrupt injection, more devices,
and full context restore / nested paging outside QEMU TCG.


# H11 - emulated 8253/8254 PIT + H10 negative result (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest pit mode=34 counter=0 (timer emulated)
vmm         : guest compute sum=45 exit=81 (guest program ok)
vmm         : guest pic icw1=11 mask read=ff (device model ok)
vmm         : selftest PASS (svm vmrun/vmmcall round trip)
```

The guest programs the PIT (mode byte 0x34 to 0x43) and reads counter 0x40; the
host emulates both intercepts and verifies the value it fed back reached the
guest. A prior attempt to inject a virtual interrupt into the guest (VMCB
eventinj and the legacy V_IRQ path) failed under QEMU TCG with SVM exit 0x7F and
the handler never ran; that experiment was removed and documented in
docs/KVM-PLAN.md H10.


# H13 - full 16550 UART block + guest serial driver (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest uart driver (lsr=60) sent "driver-ok
" exit=81 (serial driver ok)
vmm         : guest pit mode=34 counter=0 (timer emulated)
vmm         : guest compute sum=45 exit=81 (guest program ok)
vmm         : guest pic icw1=11 mask read=ff (device model ok)
vmm         : selftest PASS (svm vmrun/vmmcall round trip)
```

The I/O bitmap traps all 16550 registers 0x3F8..0x3FF. The guest polls LSR
(0x3FD, host answers 0x60) and writes each character to THR (0x3F8); the host
records the transmitted string and verifies the VMMCALL exit. That is a real
serial-driver handshake against the emulated UART, alongside the emulated
8259 PIC (H8) and 8253 PIT (H11).


# H14 - guest framebuffer aperture (16 indexed pixel writes) (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest vbe fb 16 pixels exit=81 (framebuffer aperture ok)
vmm         : guest uart driver (lsr=60) sent "driver-ok
" exit=81 (serial driver ok)
vmm         : guest compute sum=45 exit=81 (guest program ok)
```

The guest writes 16 pixels with indexed addressing into a host-backed aperture
and VMMCALLs; the host verifies every pixel equals 0xAABBCCDD. Limit stated in
KVM-PLAN.md: without guest paging/NPT the aperture is host memory reached through
the identity map, not isolated MMIO; on KVM/hardware it would point at the real
VBE framebuffer behind NPT.


# H15/H16 - PS/2 keyboard + PCI config space (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest ps2 key scancode=1e exit=81 (keyboard emulated)
vmm         : guest pci vendor byte=34 exit=81 (config space emulated)
vmm         : guest vbe fb 16 pixels exit=81 (framebuffer aperture ok)
vmm         : guest compute sum=45 exit=81 (guest program ok)
```

Keyboard controller status/data ports (0x64/0x60) and PCI config mechanism #1
(0xCF8..0xCFF) are emulated through the same IOIO intercept path; the guest reads
a scancode and a PCI vendor byte and the host verifies both values reached it.


# H17 - VBE mode-info block for the guest (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest vbe modeinfo x=1024 pitch=4096 bpp=32 (mode info ok)
vmm         : guest vbe fb 16 pixels exit=81 (framebuffer aperture ok)
vmm         : guest ps2 key scancode=1e exit=81 (keyboard emulated)
```

The host writes a VBE ModeInfoBlock (1024x768x32, pitch 4096, linear framebuffer
address) into guest memory and the guest reads XResolution from it; the host
verifies 1024 reached the guest. This is the discovery contract paired with the
H14 pixel-write aperture.


# H18 - PCI BAR0 enumeration for the guest framebuffer (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest pci bar0=13b100 expected=13b100 (bar enumeration ok)
vmm         : guest vbe modeinfo x=1024 pitch=4096 bpp=32 (mode info ok)
vmm         : guest pci vendor byte=34 exit=81 (config space emulated)
```

The guest writes a 32-bit config address to 0xCF8 and reads BAR0 from 0xCFC with
32-bit port I/O; the host returns the framebuffer aperture address and verifies
the guest stored it. Combined with H17 this is the discovery path a guest
framebuffer driver takes (PCI BAR then VBE mode info).


# H19 - ATA PIO block device over 32-bit port I/O (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest ata sector0 dword=8ec031fa expected=8ec031fa exit=81 (disk device emulated)
vmm         : guest pci bar0=13b300 expected=13b300 (bar enumeration ok)
```

The guest programs the emulated ATA drive and reads its data port with 32-bit
`in %eax,%dx`; the host serves the real disk's sector 0 (ata_read_sectors) and
verifies the guest stored its first four bytes (0x8EC031FA = the boot sector's
jump instruction). H12 had failed using 8-bit accesses; 32-bit accesses are
delivered by QEMU TCG.


# H20 - guest payload loaded from the disk and executed (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest image from /disk/guest.bin sum=55 exit=81 (guest payload from disk ok)
vmm         : guest ata sector0 dword=8ec031fa expected=8ec031fa exit=81 (disk device emulated)
vmm         : guest pci vendor byte=34 exit=81 (config space emulated)
```

The kernel writes a 32-bit guest payload to /disk/guest.bin; the VMM reads it
back and executes it in guest mode; the payload computes sum(1..10)=55 and stores
it, which the host verifies. The loaded image lives in its own buffer (a first
version reused g_guest_code and broke the PIC/PIT/PCI stubs; fixed before this
commit).


# H21 - bootloader-like disk stage2 flow (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest stage2 sum=210 exit=81 (bootloader from disk ok)
vmm         : guest image from /disk/guest.bin sum=55 exit=81 (guest payload from disk ok)
vmm         : guest ata sector0 dword=8ec031fa expected=8ec031fa exit=81 (disk device emulated)
```

The kernel writes a stage2 payload to disk LBA 2; the guest issues an ATA READ
SECTORS command, the host emulates the device transfer into guest memory, and the
guest jumps to the loaded payload, which computes sum(1..20)=210 and VMMCALLs. The
full guest-side boot path (disk -> load -> jump -> execute) is exercised.

# H22 - exception injection negative result (new)

Verified 2026-12-07. H10 (interrupt injection) was generalized to exception
injection (vector 13, type 3, with and without EV) using a valid 32-bit guarded
IDT via VMCB IDTR:

```
vmm         : guest inject v0 exit=7f isr=0 (unexpected)
vmm         : guest inject v1 exit=7f isr=0 (unexpected)
```

Both variants end in guest shutdown (0x7F) and the handler never runs, while every
non-injection gate passes (e2e PASS 103 / SKIP 1 / FAIL 0 after the experiment was
reverted). Conclusion recorded in KVM-PLAN.md: QEMU TCG SVM does not deliver
injected events; retry on hardware KVM.

# H23/H24 - stateful PIC EOI/OCW and CMOS/RTC (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest pic eoi imr=fe irr=0 exit=81 (pic eoi/ocw ok)
vmm         : guest cmos seconds=42 exit=81 (rtc emulated)
vmm         : guest stage2 sum=210 exit=81 (bootloader from disk ok)
```

The guest performs the PIC initialisation/EOI/IMR/OCW3-IRR sequence and reads a
BCD seconds value from the emulated CMOS; the host verifies both values reached
the guest. Remaining environment gap unchanged: interrupt delivery and nested
paging are not implemented by QEMU TCG (H3/H10/H22).

# H25 - minimal 8237 DMA controller emulation (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest dma status=0 exit=81 (dma controller emulated)
vmm         : guest cmos seconds=42 exit=81 (rtc emulated)
```

The guest programs the DMA command/mode registers and reads the status register;
the host emulates the chip and verifies the value reached the guest. The complete
SVM/device capability matrix (verified gates, serial markers, TCG limits) is in
docs/KVM-CAPABILITY-MATRIX.md.

# H27 - PCI multi-device enumeration (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest pci enum dev2=11111234 dev3=ffffffff (multi-device enumeration ok)
vmm         : guest dma status=0 exit=81 (dma controller emulated)
```

The guest probes two devfns through config space: 2.0 returns vendor 0x1234 /
device 0x1111, 3.0 is absent (all ones). Host verifies both values. Environment
note added to KVM-CAPABILITY-MATRIX.md: WSL /dev/kvm is not accessible to the
current user and no QEMU system binary exists in WSL, so the KVM path is not
reachable from this session.


# H28 - dynamic PIT counter + buffer fix (new)

Verified 2026-12-07 with os/tools/e2e.ps1: PASS 103 / SKIP 1 / FAIL 0.

```
vmm         : guest pit counter 1234->1233 (dynamic counter ok)
vmm         : guest pci enum dev2=11111234 dev3=ffffffff (multi-device enumeration ok)
```

The guest reads the emulated PIT channel 0 twice and the host returns a
decrementing counter (0x1234 -> 0x1233), which the guest stores and the host
verifies. A compiler-detected overrun in the H28 patch (write at offset 68 of a
64-byte result buffer) was fixed by enlarging the buffer to 128 bytes before the
commit; e2e re-ran green afterwards. Track-4 closing summary is in KVM-PLAN.md
H29 and KVM-CAPABILITY-MATRIX.md.


# H31 - KVM boot reliability (measured, intermittent)

Verified 2026-12-08 on WSL 2, QEMU 8.2.2, `-accel kvm -cpu host`, AMD Ryzen 7
6800H (Windows QEMU 11 e2e on the same image: PASS 103 / SKIP 1 / FAIL 0).

Boot reliability after the loader retry/chunk changes (30 s attempts):

```
run1 bytes=2198 booted=1 injected=0
run2 bytes=1051 booted=1 injected=0
run3 bytes=3219 booted=1 injected=2
run4 bytes=0    booted=0 injected=0
```

A successful long run earlier in the session showed the complete guest selftest
plus `guest inject exc/int ... (event delivered)`. The intermittent runs (0-byte
serial / loader hang) are a property of nested KVM here, not of the Windows e2e
path; they are recorded so no stronger claim is made.


# H32 - late stage2 serial init / NPT experiment (measured)

Measured 2026-12-08 on WSL QEMU 8.2 + KVM (AMD Ryzen 7 6800H), 40 s attempts:

```
run1 bytes=2247 boot=1 :: (npt not reached within 40 s)
     RudyOS stage2 / vbe: ok / load: kernel / load: ok / kernel entered in long mode
run2 bytes=5932 boot=1 :: vmm : npt SKIP (nested-page-fault exit=400 info1=7 gpa=13c000)
```

So the late COM1 init makes loader progress visible, and the NPT probe still
reports a nested-page fault at gpa=0x13c000 even with guest CR4.PSE and PDE A|D
pre-set. Windows QEMU 11 e2e on the same image: PASS 103 / SKIP 1 / FAIL 0.


# H33 - NPT ok with 2 MiB PS leaves (new)

Verified 2026-12-08.

Windows QEMU 11 e2e (deterministic): PASS 103 / SKIP 0 / FAIL 0, with
`npt: guest write translated to a host frame` PASS.

QEMU 8.2 + KVM (WSL, real AMD SVM), successful run:

```
vmm         : npt ok, guest wrote 12345678 to gpa 300000, host frame 4000000+100000 reads back
vmm         : npt SKIP ... (previous 4 KiB-table variant)
vmm         : guest inject exc exit=81 isr=1 (event delivered)
vmm         : guest inject int exit=81 isr=1 (event delivered)
vmm         : svm feature bits=10000009 npt=yes asids=1
```

Kernel serial TX now waits for THR-empty without a bounded spin; nested KVM had
been dropping characters in marker strings. KVM boot reliability on this host is
still intermittent (one run produced a 22 MB serial flood), documented in
KVM-PLAN.md H33.


# H34 groundwork - Linux guest assets and boot plan

Downloaded 2026-12-08 into os/build/alpine/ (git-ignored):

* vmlinuz-lts: 10,961,920 B, `Linux kernel x86 boot executable bzImage, version
  6.6.134-0-lts`
* initramfs-lts: 26,012,806 B gzip initramfs

Boot plan (boot_params + protected-mode entry + serial console) is written in
KVM-PLAN.md H34. No Linux guest boot is claimed yet.

Also recorded: stage2 hex printer was rewritten with named labels while chasing
the KVM serial flood; the flood persisted, so its root cause is still open (it
correlates with failed nested-KVM boots; QEMU 11 TCG is deterministic).


# RudyOS 0.5.0 release (2026-12-08)

Version strings bumped across the kernel and harnesses: uname now reports
`Linux rudyos 0.5.0 RudyOS 0.5.0 x86_64 Linux`, the boot banner and `sysinfo`
print `RudyOS 0.5.0`. Windows QEMU 11 e2e after the bump:

```
PASS 103 / SKIP 0 / FAIL 0
kernel.bin 373,012 B = 729 sectors (padded to 373,248)
```

Release scope and explicit limits are in docs/RELEASE-0.5.0.md: processes,
storage, `.rdy` runtime, and the verified hypervisor subset (SVM, device model,
bootloader-style disk payload, `npt ok`, event injection). Windows/Android guest
boot and the v0.5 sockets/futex/`/proc` items are not part of this release.


# RudyOS 0.5.1 - /proc virtual files (2026-12-08)

New: `/proc/cpuinfo`, `/proc/meminfo`, `/proc/version`, `/proc/uptime`,
`/proc/self/status` and `/proc/self/stat` are served as read-only virtual files
(FD_PROC in the fd table, content generated on read/lseek/stat).

Verified by busybox in ring 3 reading the files and by e2e:

```
demo        : busybox cat /proc/meminfo exit=0
demo        : busybox cat /proc/cpuinfo exit=0
MemTotal:       ... kB
processor       : 0 / vendor_id : RudyOS
PASS 107 / SKIP 0 / FAIL 0
kernel.bin 375,348 B = 734 sectors (padded to 375,808)

/proc is also a listable directory and stat works on its files:

```
demo        : busybox ls /proc exit=0
cpuinfo / meminfo / version / uptime / self
```

PASS 108 / SKIP 0 / FAIL 0.
```

Version strings bumped to 0.5.1 across the kernel and harnesses.


# RudyOS 0.5.2 - AF_UNIX socketpair (2026-12-08)

New FD_SOCK descriptor plus `socketpair` (53), `sendto` (44) and `recvfrom` (45)
syscalls backed by a kernel pipe. Freestanding user demo `os/user/socktest.c`
creates a socketpair, sends "ping" on one endpoint and receives it on the other.

Verified (Windows QEMU 11 e2e):

```
demo        : socktest socketpair exit=0
sockpair-ok
PASS 110 / SKIP 0 / FAIL 0
kernel.bin 381,460 B = 746 sectors (padded to 381,952)
```

The demo also runs natively on the host (static ELF, same syscall numbers) as a
build-time sanity check. Limits: only socketpair(AF_UNIX, SOCK_STREAM); the two
endpoints share one pipe buffer; bind/listen/accept/connect and AF_INET are not
implemented yet. Docs: RELEASE-0.5.2.md.


# RudyOS 0.5.3 - futex ABI slice (2026-12-08)

New syscall 202 futex: FUTEX_WAIT returns EAGAIN on a mismatched value and
otherwise polls cooperatively with a relative timeout plus a bounded spin cap;
FUTEX_WAKE reports 0 woken (no queue yet). Freestanding demo os/user/futex.c
asserts the paths (also runs natively on the host as a sanity check).

Verified (Windows QEMU 11 e2e):

```
demo        : futex demo exit=0
futex-ok
PASS 112 / SKIP 0 / FAIL 0
kernel.bin 386,756 B = 756 sectors (padded to 387,072)
```

An earlier revision hung the boot in a matched-value WAIT (timer seconds did not
advance inside the syscall); the bounded spin cap fixed it, documented in
RELEASE-0.5.3.md. Limits: no waiter queue, no bitset/requeue, no AF_INET yet.


# Final state at RudyOS 0.5.3 (2026-12-08)

Verified with `os/tools/e2e.ps1`: **PASS 112 / SKIP 0 / FAIL 0**;
kernel.bin 386,756 B = 756 sectors (padded to 387,072); commit 583a97a.

Masterplan status:

* track 1 (process model): done and e2e-verified;
* track 2 (storage): done and e2e-verified (ext2/FAT/RFS + e2fsck-clean write);
* track 3 (.rdy on RudyOS): done (R1-R5);
* track 4 (KVM guest for Windows/Android): hypervisor core + NPT + event
  injection + device model + bootloader-style disk payload verified; a Windows
  or Android guest still does not boot. Blocking conditions: QEMU TCG cannot
  deliver events or run a 64-bit guest (0x7F) and has no NPT for the 4 KiB
  variant; WSL nested KVM is intermittent (22 MB serial-flood runs observed);
  WHPX fails on this host; no KVM-capable Linux host with QEMU is available.

See KVM-CAPABILITY-MATRIX.md "Final measured status" for the per-gate list.


# RudyOS 0.5.4 - AF_UNIX bind/listen/accept/connect (2026-12-08)

Listeners are registered by path (up to 4, sockaddr_un family 1); connect queues
a pipe on the listener and accept returns a new FD_SOCK for it. Freestanding
demo os/user/unixsock.c does the full round trip in one process.

Verified (Windows QEMU 11 e2e):

```
demo        : unixsock accept/connect exit=0
unix-ok
PASS 114 / SKIP 0 / FAIL 0
kernel.bin 393,476 B = 769 sectors (padded to 393,728)
```

Limits: shared pipe buffer per connection (rendezvous semantics, not full
duplex), no AF_INET, accept returns EAGAIN when empty. An earlier fork-based
version failed because listener lookup was keyed by pid; it is now keyed by fd
so fork inheritance works, and the single-process demo avoids scheduler races.


# RudyOS 0.5.5 - futex waiter queue (2026-12-08)

FUTEX_WAIT now blocks on a kernel waiter table (WAIT_FUTEX block kind) and
FUTEX_WAKE readies matching waiters via task_wake_futex. A kernel-context
selftest at boot creates a waiter task, sets the shared word, wakes it and
reports the result.

Verified (Windows QEMU 11 e2e):

```
futex       : waiter queue PASS (block/wake round trip)
demo        : futex demo exit=0
futex-ok
PASS 115 / SKIP 0 / FAIL 0
kernel.bin 394,340 B = 771 sectors (padded to 394,752)
```

A userland clone(CLONE_VM)+blocked-thread demo hung the boot and was reverted;
the queue itself is verified by the kernel selftest. Limits: global address
keys, no fork/exit waiter cancellation, no bitset/requeue. Docs:
RELEASE-0.5.5.md.


# KVM verification attempt at 0.5.5 (measured negative)

Four 60 s WSL KVM boots of the 0.5.5 image all flooded the serial port (5.9-6.5
MB of '0' characters) and never reached a kernel marker:

```
run1 bytes=5997884 inject=0 shell=0
run2 bytes=6369951 inject=0 shell=0
run3 bytes=6444929 inject=0 shell=0
run4 bytes=6471541 inject=0 shell=0
```

Same image on Windows QEMU 11: PASS 115 / SKIP 0 / FAIL 0. Recorded as the
recurring nested-KVM instability; no H34/H35 or Android claim is made.


# futex timeout waits (2026-12-08)

FUTEX_WAIT with a relative timeout now polls cooperatively (bounded spin +
deadline) instead of blocking, because the scheduler has no timer-driven wake
queue; no-timeout waits still use the waiter queue. Verified: Windows QEMU 11
e2e PASS 115 / SKIP 0 / FAIL 0, kernel 394,404 B = 771 sectors.


# RudyOS 0.5.6 - /proc/self/maps + cmdline (2026-12-08)

Two new generated /proc files: /proc/self/maps (fixed user windows in Linux
maps format) and /proc/self/cmdline (task name). /proc listing stays unchanged.

Verified (Windows QEMU 11 e2e):

```
demo        : busybox cat /proc/self/maps exit=0
demo        : busybox cat /proc/self/cmdline exit=0
00400000-00800000 r-xp 00000000 00:00 0 /apps/cat
busybox
PASS 119 / SKIP 0 / FAIL 0
kernel.bin 395,076 B = 772 sectors (padded to 395,264)
```

Note: adding maps/cmdline to the top-level /proc listing broke `ls /proc` (stat
of /proc/maps does not exist); they are reachable as /proc/self/maps and
/proc/self/cmdline and the listing was corrected.


# RudyOS 0.5.7 - getsockname for AF_UNIX (2026-12-08)

syscall 51 returns the bound sockaddr_un path for a listener (family 1 + path +
length). The unixsock demo verifies the returned path and prints unix-name-ok
before the existing round trip.

Verified (Windows QEMU 11 e2e):

```
unix-name-ok
unix-ok
PASS 120 / SKIP 0 / FAIL 0
kernel.bin 395,508 B = 773 sectors (padded to 395,776)
```


# RudyOS 0.5.8 - getpeername + shutdown (2026-12-08)

getpeername (52) returns the AF_UNIX family sockaddr/length for a socket;
shutdown (48) drops the matching pipe endpoint references. The unixsock demo
verifies the peer family and calls SHUT_WR after sending, then receives the
buffered data.

Verified (Windows QEMU 11 e2e):

```
unix-name-ok
unix-peer-ok
unix-ok
PASS 121 / SKIP 0 / FAIL 0
kernel.bin 396,260 B = 774 sectors (padded to 396,288)
```


# RudyOS 0.5.9 - /proc/mounts + /proc/self/fd (2026-12-08)

/proc/mounts lists the fixed mount table in Linux format; /proc/self/fd prints
one line per used descriptor with its backend kind. Busybox cat reads both.

Verified (Windows QEMU 11 e2e):

```
demo        : busybox cat /proc/mounts exit=0
demo        : busybox cat /proc/self/fd exit=0
proc /proc proc ro 0 0
0 -> stdio
PASS 125 / SKIP 0 / FAIL 0
kernel.bin 396,996 B = 776 sectors (padded to 397,312)
```


# RudyOS 0.5.10 - /proc/loadavg + /proc/stat, busybox uptime (2026-12-08)

/proc/loadavg and /proc/stat complete the set busybox uptime reads. The demo runs
busybox uptime and cats /proc/stat.

Verified (Windows QEMU 11 e2e):

```
demo        : busybox uptime exit=0
demo        : busybox cat /proc/stat exit=0
load average
cpu  0 0 0
PASS 129 / SKIP 0 / FAIL 0
kernel.bin 397,508 B = 777 sectors (padded to 397,824)
```


# RudyOS 0.5.11 - unlink/unlinkat on /disk (2026-12-08)

unlink (87) and unlinkat (263) remove a file from the writable RFS; /ext2 and
/fat stay read-only. Demo uses busybox sh: create /disk/unlinkme, rm it, verify
it is gone.

Verified (Windows QEMU 11 e2e):

```
demo        : busybox rm /disk exit=0
unlink-ok
PASS 131 / SKIP 0 / FAIL 0
kernel.bin 398,980 B = 780 sectors (padded to 399,360)
```


# KVM CPU-model attempts at 0.5.11 (measured negative)

Four 30 s WSL KVM boots with `-cpu host`, `EPYC`, `max`, `qemu64,+svm` all
flooded the serial port (3.5 MB) and never reached a kernel marker. The
instability is not CPU-model specific; Windows QEMU 11 e2e on the same image is
PASS 131.


# RudyOS 0.5.12 - chdir + per-task cwd (2026-12-08)

chdir (80) stores a validated directory in Task.cwd, getcwd returns it, and
sys_open resolves relative paths against it. Demo: cd /disk, write/read an
absolute file, pwd -> /disk.

Verified (Windows QEMU 11 e2e): PASS 133 / SKIP 0 / FAIL 0;
kernel.bin 399,812 B = 781 sectors (padded to 399,872).

Measured limit: a relative `cat rel.txt` after cd /disk still failed (EPERM, path
fell through to ramfs); the demo uses absolute paths for file I/O while
chdir/getcwd are verified. Relative resolution is not yet proven through busybox
cat; stat/unlink do not resolve relative paths.


# RudyOS 0.5.13 - fork inherits cwd (2026-12-08)

Bugfix: fork created children with cwd "/" instead of copying the parent's, so a
relative `cat rel.txt` after `cd /disk` resolved against "/" and failed with
EPERM. proc.c now copies parent->cwd on fork.

Verified (Windows QEMU 11 e2e):

```
demo        : busybox cd relative exit=0
rfs-data
/disk
PASS 133 / SKIP 0 / FAIL 0
kernel.bin 399,844 B = 781 sectors (padded to 399,872)
```

Limits: stat/unlink do not resolve relative paths; chdir accepts only mounted
root directories.


# RudyOS 0.5.14 - relative stat/unlink (2026-12-08)

stat(4)/lstat(6) and unlink(87)/unlinkat(263) now resolve relative paths against
Task.cwd. The chdir demo also verifies [ -e rel.txt ] and rm rel.txt relative.

Verified (Windows QEMU 11 e2e):

```
stat-rel-ok
unlink-rel-ok
demo        : busybox cd relative exit=0
PASS 135 / SKIP 0 / FAIL 0
kernel.bin 399,652 B = 781 sectors (padded to 399,872)
```

Limits: chdir accepts only mounted root directories; path resolution is plain
concatenation (no .. normalisation, no symlinks).


# RudyOS 0.5.15 - access/faccessat (2026-12-08)

access(21)/faccessat(269) resolve relative paths and report existence (mounted
dirs, ramfs, /disk, /fat, /ext2, /proc names); no permission model, so existing
files are reported accessible.

Verified (Windows QEMU 11 e2e):

```
access-ok
access-neg-ok
demo        : busybox cd relative exit=0
PASS 137 / SKIP 0 / FAIL 0
kernel.bin 399,332 B = 780 sectors (padded to 399,360)
```


# RudyOS 0.5.16 - chmod/fchmod/fchmodat (2026-12-08)

chmod(90)/fchmod(91)/fchmodat(268) are accepted: the path is resolved and must
exist; mode bits are accepted and ignored because RudyOS has no permission model
(documented, not silent). Demo: chmod 755 a.txt -> chmod-ok.

Verified (Windows QEMU 11 e2e): PASS 138 / SKIP 0 / FAIL 0;
kernel.bin 399,748 B = 781 sectors (padded to 399,872).


# RudyOS 0.5.17 - rename/renameat on /disk (2026-12-08)

rename(82)/renameat(264) copy the file (4 KiB cap) to the new /disk name and
unlink the old entry; other mounts return EROFS. Demo: mv a.txt b.txt -> cat
b.txt -> rename-ok.

Verified (Windows QEMU 11 e2e): PASS 139 / SKIP 0 / FAIL 0;
kernel.bin 400,260 B = 782 sectors (padded to 400,384).

Limits: copy+unlink (not atomic), 4 KiB cap, no cross-fs or directory rename.


# RudyOS 0.5.18 - busybox id works (2026-12-08)

getgroups(115) returns zero supplementary groups; uid/gid getters already
returned 0. busybox id now prints uid=0 gid=0 and exits 0.

Verified (Windows QEMU 11 e2e): PASS 141 / SKIP 0 / FAIL 0;
kernel.bin 400,292 B = 782 sectors (padded to 400,384).


# RudyOS 0.5.19 - statfs/fstatfs, busybox df (2026-12-08)

statfs(137)/fstatfs(138) fill a 120-byte statfs per mount (rfs/0xEF53/0x4d44/
0x9fa0) with fixed block counts; busybox df prints its standard header and
exits 0.

Verified (Windows QEMU 11 e2e): PASS 143 / SKIP 0 / FAIL 0;
kernel.bin 401,348 B = 784 sectors (padded to 401,408).

Limits: fixed approximations, no free-block accounting, no f_flags/fsid.


# RudyOS 0.5.20 - utimensat/futimens, busybox touch (2026-12-08)

utimensat(280)/futimens(282) accept timestamp requests (no storage) when the
path exists; busybox touch /disk/t.txt succeeds and the file is visible via
[ -e t.txt ] after cd /disk.

Verified (Windows QEMU 11 e2e): PASS 146 / SKIP 0 / FAIL 0;
kernel.bin 401,700 B = 785 sectors (padded to 401,920).

Limits: timestamps are not stored or reported.


# RudyOS 0.5.21 - /proc/<pid> directories (2026-12-08)

/proc/<pid> lists stat/status/cmdline/maps/comm and /proc lists live pids;
cat /proc/1/status prints Name: kinit. busybox ps exits 0 (no table yet).

Verified (Windows QEMU 11 e2e): PASS 150 / SKIP 0 / FAIL 0;
kernel.bin 403,812 B = 789 sectors (padded to 403,968).

Limits: pids up to 2047, five files per pid, no per-pid fd; ps output table not
verified.


# H35 retry at 0.5.21 with TCG -cpu max (measured negative)

Re-added the 64-bit long-mode guest and booted under Windows QEMU 11 TCG with
-cpu max: `guest longmode rax=0 exit=7f (unexpected)`; long mode still fails
regardless of CPU model. Reverted; e2e PASS 150 / SKIP 0 / FAIL 0; kernel
403,812 B = 789 sectors.


# RudyOS 0.5.22 - busybox ulimit (2026-12-08)

getrlimit/setrlimit/prlimit64 already existed; this release adds the busybox
ulimit -n demo (16) plus echo rlimit-ok, asserted by both harnesses. Windows
QEMU is missing from the workspace, so the WSL e2e-linux.sh harness is the gate:

```
PASS 155 / SKIP 0 / FAIL 0
kernel.bin 403,940 B = 789 sectors (padded to 403,968)
```


# RudyOS 0.5.23 - busybox free/date/hostname (2026-12-08)

Demos for busybox free (Mem: line from /proc/meminfo), date and hostname
(rudyos). No kernel changes. Verified through the WSL gate:

```
PASS 160 / SKIP 0 / FAIL 0
kernel.bin 404,356 B = 790 sectors (padded to 404,480)
```


# RudyOS 0.5.24 - busybox wc/stat (2026-12-08)

Demos for busybox wc -c /ext2/hello.txt (38 bytes) and stat (File: header); no
kernel changes. Verified via the WSL gate:

```
PASS 164 / SKIP 0 / FAIL 0
kernel.bin 404,612 B = 791 sectors (padded to 404,992)
```


# RudyOS 0.5.25 - MAP_SHARED + futex across fork (2026-12-08)

mmap(MAP_SHARED|MAP_ANONYMOUS) allocates one 2 MiB frame recorded with its owner
pid; fork maps the same physical frame at the same VA in the child, so the demo
shmfutex blocks a child in FUTEX_WAIT while the parent writes the word and
calls FUTEX_WAKE.

Verified via the WSL gate:

```
shm-futex-ok
demo        : shm futex exit=0
PASS 166 / SKIP 0 / FAIL 0
kernel.bin 410,212 B = 802 sectors (padded to 410,624)
```

Limits: 4 slots, 2 MiB each, never freed; fork children still start with rbp=0
(kernel does not restore callee-saved registers), so the demo reloads the shared
pointer from a global; a general register-inheritance patch was tried and
reverted after breaking existing fork paths.


# RudyOS 0.5.26 - busybox cp across mounts (2026-12-08)

Copy /ext2/hello.txt (read-only ext2) to /disk/copy.txt (writable RFS), cat it
back, verify existence and remove it.

```
PASS 169 / SKIP 0 / FAIL 0
kernel.bin 410,436 B = 802 sectors (padded to 410,624)
```


# RudyOS 0.5.27 - fork inherits callee-saved registers (2026-12-08)

Task.user_regs[6] carries rbx/rbp/r12-r15 from the parent's syscall frame;
syscall_fork_regs() copies them and enter_user_regs() loads them before iretq.
os/user/shmfutex.c keeps the shared pointer in a register across fork, so its
shm-futex-ok marker is direct evidence.

```
PASS 169 / SKIP 0 / FAIL 0
kernel.bin 410,532 B = 802 sectors (padded to 410,624)
```

Correction: the earlier 8 failures were caused by the unscoped shared-mmap
registry, not by register inheritance; after owner scoping the fix is green.


# RudyOS 0.5.28 - /proc/<pid>/fd (2026-12-08)

/proc/<pid>/fd lists one entry per open descriptor of that task (DT_LNK);
ls /proc/1/fd and [ -d /proc/1/fd ] both work.

```
demo        : proc fd exit=0
procfd-ok
PASS 171 / SKIP 0 / FAIL 0
kernel.bin 410,916 B = 803 sectors (padded to 411,136)
```

Limits: numbers only; no readlink/fdinfo, /proc/<pid>/fd/<n> not openable.


# RudyOS 0.5.29 - readlink(/proc/<pid>/fd/<n>) (2026-12-08)

readlink(89)/readlinkat(267) resolve /proc/<pid>/fd/<n> to a synthesised target
per descriptor kind (/dev/console, pipe:[n]r|w, /disk/..., socket:[n], ...) and
/proc/self/exe to /bin/busybox. Demo: ls -l /proc/1/fd -> readlink-ok.

```
PASS 173 / SKIP 0 / FAIL 0
kernel.bin 412,292 B = 806 sectors (padded to 412,672)
```

Limits: synthesised targets, no stat on the link entries.


# RudyOS 0.5.30 - stat/lstat on /proc/<pid>/fd/<n> (2026-12-08)

stat/lstat on the descriptor entries returns S_IFLNK/0777 with the readlink
target size; stat_path_kernel rewrites /proc/self/... to /proc/<pid>/..., so
busybox test -L /proc/self/fd/0 succeeds (fdlink-ok).

```
readlink-ok
fdlink-ok
PASS 174 / SKIP 0 / FAIL 0
kernel.bin 412,580 B = 806 sectors (padded to 412,672)
```


# RudyOS 0.5.31 - poll(7) (2026-12-08)

poll(7) over up to 64 pollfds: POLLIN (data or pipe EOF), POLLOUT (pipe space),
POLLNVAL for bad fds; timeout 0 probes, positive timeouts sleep 1 ms per step.
Pipe helpers pipe_buffered()/pipe_writers() added. Demo polltest: pipe, write a
byte, poll the read end, expect POLLIN -> poll-ok.

```
PASS 176 / SKIP 0 / FAIL 0
kernel.bin 418,276 B = 817 sectors (padded to 418,304)
```

Limits: files/sockets/stdin always ready, no ppoll/signal mask, no POLLPRI/HUP.


# RudyOS 0.5.32 - select(23) (2026-12-08)

select(23) supports 64 descriptors with 8-byte fd_sets, optional timeval, and
shares readiness logic with poll via fd_ready(). polltest additionally selects on
the pipe read end before printing poll-ok.

```
demo        : poll pipe exit=0
poll-ok
PASS 176 / SKIP 0 / FAIL 0
kernel.bin 419,140 B = 819 sectors (padded to 419,328)
```


# RudyOS 0.5.33 - /proc/<pid>/fdinfo/<n> (2026-12-08)

fdinfo directories list descriptor numbers; fdinfo/<n> renders pos:/flags:/
mnt_id: from the target task. sys_open now rewrites /proc/self/... like stat,
except the legacy /proc/self/fd file. Demo: cat /proc/self/fdinfo/1 | grep pos:
-> fdinfo-ok (redirects to the unimplemented /dev/null were removed).

```
readlink-ok
fdlink-ok
fdinfo-ok
PASS 177 / SKIP 0 / FAIL 0
kernel.bin 420,228 B = 821 sectors (padded to 420,352)
```

Limits: flags synthesised, mnt_id always 0, read-only.


# RudyOS 0.5.34 - /dev/null, /dev/zero, /dev/tty (2026-12-08)

FD_DEV nodes: null discards writes and reads EOF; zero returns zero bytes from a
static page (cap 4 KiB); tty echoes writes to the console. open/stat recognise
the paths (S_IFCHR 0666) and readlink names the node. Demo: echo x > /dev/null,
[ -c /dev/null ] -> devnull-ok, head -c 4 /dev/zero | wc -c.

```
PASS 179 / SKIP 0 / FAIL 0
kernel.bin 424,900 B = 830 sectors (padded to 424,960)
```

Limits: three fixed nodes, no /dev listing, no mknod/random/PTY; tty reads EOF.


# RudyOS 0.5.35 - /dev directory (2026-12-08)

/dev is a virtual directory (kind 11) listing null, zero, tty as DT_CHR; ls /dev
and [ -d /dev ] work.

```
demo        : dev nodes exit=0
devdir-ok
devnull-ok
PASS 180 / SKIP 0 / FAIL 0
kernel.bin 425,060 B = 831 sectors (padded to 425,472)
```

Limits: fixed read-only list, no mknod/shm/pts.


# RudyOS 0.5.36 - /dev/random and /dev/urandom (2026-12-08)

Both names map to FD_DEV idx 3 and return up to 256 bytes from a global
xorshift32 generator; writes are discarded; they appear in /dev as char devices.
Demo: head -c 8 /dev/urandom | wc -c; echo urandom-ok.

```
PASS 181 / SKIP 0 / FAIL 0
kernel.bin 425,068 B = 831 sectors (padded to 425,472)
```

Limits: not cryptographic, fixed seed, 256-byte cap, identical semantics.


# RudyOS 0.5.37 - chown family (2026-12-08)

chown(92)/lchown(94)/fchown(93)/fchownat(260) resolve the path (or fd) and
accept the request; ownership is not stored (no uid/gid model, documented).
Demo: chown 0:0 /disk/own.txt -> chown-ok.

```
PASS 183 / SKIP 0 / FAIL 0
kernel.bin 426,636 B = 834 sectors (padded to 427,008)
```

Limits: ownership validated but ignored; stat reports uid/gid 0.


# RudyOS 0.5.38 - eventfd/eventfd2 (2026-12-08)

FD_EVENT descriptors carry a counter in Fd.pos; write adds 8 bytes, read
returns/resets the counter (EAGAIN at zero), poll reports POLLIN when non-zero
and POLLOUT while writable. Demo eventfdt: create, write 1, poll, read 1, poll
again -> eventfd-ok.

```
PASS 185 / SKIP 0 / FAIL 0
kernel.bin 431,980 B = 844 sectors (padded to 432,128)
```

Limits: no blocking read (EAGAIN), no EFD_SEMAPHORE, only EFD_CLOEXEC accepted.


# RudyOS 0.5.39 - sysinfo(99) (2026-12-08)

sysinfo(99) fills uptime, totalram (mem_usable_bytes), live procs count and
mem_unit 1; loads/free/shared/buffer/swap are zero. Demo sysinfot requires
totalram > 0 and procs > 0 -> sysinfo-ok.

```
demo        : sysinfo exit=0
sysinfo-ok
PASS 187 / SKIP 0 / FAIL 0
kernel.bin 436,908 B = 854 sectors (padded to 437,248)
```

Limits: no load averages, free memory or swap accounting.


# RudyOS 0.5.40 - timerfd + ramfs growth (2026-12-08)

timerfd_create(283)/settime(286)/gettime(287) implement one-shot and
fixed-interval MONOTONIC timers (Fd.pos=next expiry, Fd.size=interval,
Fd.idx=armed); reads return expiration counts, poll reports POLLIN once expired.
RAMFS_MAX_FILES raised 16->32 and the arena moved 0x140000->0x180000 because
.bss had grown into it (this fixed silently failing ramfs_add calls that had
removed the ext2/fat/rfs demos). Demo timerfdt: 50 ms one-shot, sleep 120 ms,
poll, read -> timerfd-ok.

```
demo        : timerfd exit=0
timerfd-ok
PASS 189 / SKIP 0 / FAIL 0
kernel.bin 443,196 B = 866 sectors (padded to 443,392)
```

Limits: no ABSTIME/cancel-on-set/blocking read; 32 files / 512 KiB ramfs cap.


# RudyOS 0.5.41 - signalfd/signalfd4 (2026-12-08)

FD_SIGFD descriptors store an 8-byte mask; read returns pending masked signals
and clears them (EAGAIN otherwise), poll reports POLLIN while pending. Demo
signalfdt blocks SIGUSR1, kills itself, polls and reads the sigset.

Also fixed the bad SYS_FUTIMENS==282 define (282 is signalfd); futimens is
served by utimensat(280).

```
demo        : signalfd exit=0
signalfd-ok
PASS 191 / SKIP 0 / FAIL 0
kernel.bin 448,812 B = 877 sectors (padded to 449,024)
```

Limits: mask not used at delivery, no SFD_NONBLOCK bookkeeping, no write.


# RudyOS 0.5.42 - KVM boot fix (2026-12-09)

stage2 puts/ph_digit now wait (bounded) for COM1 THR-empty before each outb;
without it KVM logged ~1 MB of NUL/'0' with no messages. Kernel reads retry
INT13 three times (drive reset between tries) in 32-sector chunks.

Measured:
* 3 consecutive KVM boots reached the kernel banner (bytes 1109/1109/1465).
* os/tools/e2e-kvm.sh under real KVM: PASS 32 / SKIP 0 / FAIL 0 (NPT, event
  injection, H30/H33 guest tests).
* os/tools/e2e-linux.sh (TCG): PASS 191 / SKIP 0 / FAIL 0;
  kernel.bin 448,812 B = 877 sectors.

Open, measured: nested KVM stayed intermittent afterwards (5 consecutive 15 s
boots gave 0 serial bytes); H35 64-bit guest under KVM exits 0xFFFFFFFF
(unexpected, reverted); Windows QEMU missing; H34/H35/Android unrun.


# RudyOS 0.5.43 - H35 64-bit guest on real KVM (2026-12-09)

H35's VMCB omitted EFER.LMA, so real AMD SVM rejected the state (VMRUN failed,
exit 0xFFFFFFFF). Setting EFER = SVME|LME|LMA makes the long-mode guest run and
VMMCALL with rax=0x12345678:

```
vmm         : guest longmode rax=12345678 exit=81 (64-bit guest ok)
```

Gate results (same WSL invocation as the build):
* os/tools/e2e-kvm.sh (real KVM, svm): PASS 33 / SKIP 0 / FAIL 0, including the
  new H35 check; kernel 449,340 B = 878 sectors.
* os/tools/e2e-linux.sh (TCG): PASS 191 / SKIP 0 / FAIL 0.

Operational note: build and boot in one WSL invocation; a cold distro can read a
stale/partial image and log nothing.


# RudyOS 0.5.44 - H34 slice A: Alpine bzImage probe (2026-12-09)

build.sh appends vmlinuz-lts (LBA 40960) and initramfs-lts (LBA 65536) to the
image and generates h34_image.h; ata_read_multi() does multi-sector PIO. The H34
probe validates the Linux boot header:

```
h34         : bzImage HdrS setup=39 code32=100000 bytes=10961920
```

Gates (build and boot in one WSL invocation):
* e2e-kvm.sh (real KVM): PASS 34 / SKIP 0 / FAIL 0 (H34 header + H35 long mode).
* e2e-linux.sh (TCG): PASS 191 / SKIP 0 / FAIL 0.
* kernel.bin 449,884 B = 879 sectors (padded to 450,048); image ~59.5 MB.

Slice B (payload copy) stalls at LBA 41320 for both 64- and 32-sector chunks and
was removed for safety; setup sectors load fine. Next: debug that transfer, then
fill boot_params and enter the 32-bit Linux decompressor.


# H34 Linux-guest partial progress on real KVM (2026-12-09, rounds 63-78)

Measured on AMD Ryzen 7 6800H, /dev/kvm under WSL (root or chmod 666), QEMU 8.2
with `-accel kvm -cpu host`, image built with `H34_BOOT=1 H34_STUB=1 H34_FAST=1`:

* Alpine vmlinuz-lts (10,961,920 B) and initramfs-lts (26,012,806 B) are
  appended to the image at LBA 40960/65536; the header probe reports
  `bzImage HdrS setup=39 code32=100000 bytes=10961920`.
* The protected-mode payload at guest GPA 0x100000 is byte-identical to
  vmlinuz-lts at file offset 0x5000 (`fc fa 8d a6 e8 01 00 00`).
* Linux enters 64-bit long mode: `efer=0x1500` (SVME|LME|LMA), own CR3 built.
* Guest memory is isolated in a 128 MiB NPT window (GPA 0..128 MiB -> HPA
  128..256 MiB); host frame pool capped at 128 MiB.
* A stack assist maps the decompressor stack page 0xfffc93f8 and Linux advances
  from RIP 0x10025a to 0x1002a5.
* It then faults on a high-half address (0xffffffffb92ff39a, PML4[511]) and hits
  #UD; guest VGA text buffer is empty, no Linux serial output appears.
* bzImage relocation fields fit the window (pref 16 MiB + init_size 36.3 MiB),
  so the remaining issue is the boot_params/handover path, not relocation.

Not achieved: serial/userspace Linux boot, and therefore the Android image.
Gates for the default image remain: e2e-kvm PASS 34 / SKIP 0 / FAIL 0,
e2e-linux PASS 191 / SKIP 0 / FAIL 0, kernel 449,916 B = 879 sectors.
