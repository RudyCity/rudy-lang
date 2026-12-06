# ABI required syscalls — real static musl busybox (x86-64)

Status: **measured**, not guessed. Every syscall, argument, return value and count
below was captured by `os/tools/syscall_trace.c` (new self-contained ptrace tracer)
from the **real binary** `os/build/busybox` executing on a real Linux kernel (WSL2,
5.15.146.1-microsoft-standard-WSL2). Nothing here is inferred from source code.

Audience: RudyOS kernel/ABI work. The last section compares this measured surface
against what `os/kernel/syscall.c` dispatches today (read-only review) and lists the
concrete blockers.

---

## 1. Artifact under test

| Property | Value |
|---|---|
| Path | `os/build/busybox` |
| Size | 1,025,960 bytes |
| SHA-256 | `6d4ae568988ee24beb9dac4afdac4df67f90bbaed6ca47628da35ff5eb632a4c` |
| Format | ELF64, LSB, `ET_EXEC` (not PIE), `EM_X86_64` |
| Static | yes (`ldd`: "not a dynamic executable"; no `PT_INTERP`) |
| Entry | `0x401eb9` |
| Build-ID | `a3fee4ba29b2efb1954d6800a92dff394c777906` |
| Program headers | 9, 4 × `PT_LOAD` (vaddr `0x400000`, `0x401000`, `0x4c8000`, `0x4f7450`) |
| Provenance | Alpine busybox-static 1.36.1 (musl libc), stripped |
| Native smoke test | `echo`, `uname`, `sh`, `ls` all ran natively in WSL and produced correct output |

`file(1)` output:

```
os/build/busybox: ELF 64-bit LSB executable, x86-64, version 1 (SYSV),
statically linked, BuildID[sha1]=a3fee4ba29b2efb1954d6800a92dff394c777906, stripped
```

`readelf -h`: `Class: ELF64`, `Type: EXEC`, `Entry point address: 0x401eb9`.

---

## 2. Method and exact commands

### 2.1 Host environment

| Item | Value |
|---|---|
| Host | Windows 11, repo at `G:\project\rudy-lang` |
| Linux | WSL2 Ubuntu 24.04, `Linux Legion5Good 5.15.146.1-microsoft-standard-WSL2 #1 SMP ... x86_64` |
| Compiler | `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0` |
| `strace` | **not installed** — tracer written for this task |
| Yama ptrace LSM | not present (`/proc/sys/kernel/yama/ptrace_scope` does not exist) |
| ptrace | works unprivileged; `PTRACE_TRACEME` + `PTRACE_GETREGS` + `PTRACE_GET_SYSCALL_INFO` all succeed (summary line says `syscall_info=ok` in every run) |

There was **no ptrace restriction to work around** on this WSL kernel. The tracer
still carries a fallback classifier (toggling state machine) for kernels older
than 5.3 that do not implement `PTRACE_GET_SYSCALL_INFO`; it was not needed and
was not exercised here.

### 2.2 Build

```
cd /mnt/g/project/rudy-lang
gcc -O2 -Wall -Wextra -o /tmp/syscall_trace os/tools/syscall_trace.c
```

Result: clean build, no warnings, 59,416-byte binary (`BUILD_CLEAN`).

### 2.3 Tracer CLI

```
syscall_trace [options] -- PROGRAM [ARGS...]
  --max N        stop after N syscall entries, detach, let PROGRAM finish untraced
  --out FILE     write the per-syscall trace to FILE (default stdout)
  --raw          no argument decoding (pure register dump)
  --deny LIST    seccomp probe: listed syscalls (names or numbers) return -ENOSYS;
                 the special token mmap_fixed fails only mmap(..., MAP_FIXED, ...)
                 with -ENOMEM
  -h, --help
```

Every trace line is one stop. Entry lines carry all six x86-64 argument registers
in ABI order (`rdi, rsi, rdx, r10, r8, r9`), the syscall number, the resolved name,
and best-effort decoded arguments (paths, argv, mmap prot/flags, sigaction, …).
Exit lines carry the kernel return value (`-errno` form for failures) and the
errno name. The tracer prints the child exit status and a per-syscall count summary
on stderr.

Example output shape (from the real busybox run):

```
ENTRY      1 nr= 59 execve                 rdi=0x... ... path=".../busybox" argv=[...,"echo","hello"]
EVENT      0 PTRACE_EVENT_EXEC (execve image installed)
EXIT       1 nr= 59 execve                 ret=0
ENTRY      2 nr=158 arch_prctl             rdi=0x... rsi=0x4fb738 ... code=0x1002(ARCH_SET_FS) addr=0x4fb738
EXIT       2 nr=158 arch_prctl             ret=0
...
ENTRY     18 nr=  1 write                  ... fd=1 count=6 data="hello\n"
EXIT      18 nr=  1 write                  ret=6
ENTRY     20 nr=231 exit_group             ... status=0
```

### 2.4 The four baseline runs

```
B=/mnt/g/project/rudy-lang/os/build/busybox
T=/tmp/syscall_trace
D=/mnt/c/Users/USER/AppData/Local/Temp/rudyos_trace

$T --out $D/1_echo.trace  -- $B echo hello          > $D/1_echo.stdout  2> $D/1_echo.stderr
$T --out $D/2_uname.trace -- $B uname -a             > $D/2_uname.stdout 2> $D/2_uname.stderr
$T --out $D/3_sh.trace    -- $B sh -c "echo x"       > $D/3_sh.stdout    2> $D/3_sh.stderr
$T --out $D/4_ls.trace    -- $B ls /                 > $D/4_ls.stdout   2> $D/4_ls.stderr
```

Program stdout confirmed the applets really ran:

```
$ cat 1_echo.stdout   -> hello
$ cat 2_uname.stdout  -> Linux Legion5Good 5.15.146.1-microsoft-standard-WSL2 #1 SMP Thu Jan 11 04:09:03 UTC 2024 x86_64 Linux
$ cat 3_sh.stdout     -> x
$ cat 4_ls.stdout     -> Docker / bin / bin.usr-is-merged / boot / dev / ... / var   (172 bytes, 27 entries)
```

All four exited with status 0 (`child_exit_code=0`), and all four were traced with
`syscall_info=ok` and `detached=0` (full traces, no truncation).

Because these DSH tool calls start a fresh WSL session that may reclaim `/tmp`,
trace artifacts were stored on the persistent Windows mount
(`/mnt/c/Users/USER/AppData/Local/Temp/rudyos_trace/`). This is a WSL/`/tmp`
lifetime quirk, **not** a ptrace limitation.

### 2.5 Seccomp ENOSYS probe runs (`--deny`)

To turn "was it called?" into "is it required?", the tracer can install a seccomp
filter in the child that makes selected syscalls return `-ENOSYS`, while still
ptracing them (entry/exit stops are preserved, so the `-38` is visible in the
trace). Each probe ran the same four busybox command lines, e.g.:

```
$T --deny setuid     -- $B echo hello
$T --deny ioctl      -- $B uname -a
$T --deny rt_sigaction -- $B sh -c "echo x"
$T --deny lstat      -- $B ls /
$T --deny mmap_fixed -- $B echo hello
$T --deny mmap_fixed -- $B ls /
```

No privileges are needed (`PR_SET_NO_NEW_PRIVS` + `SECCOMP_MODE_FILTER`), and it
works while being ptraced on this kernel. Results are in §6.

---

## 3. Observed syscall surface — all four runs

25 distinct syscall names were called in total (out of the 462 x86-64 numbers).
Counts are syscall-entry counts. Exit stops are always `entries - 1` because
`exit_group` has no syscall-exit stop (the process is gone), which is normal.

Legend for the run columns: `-` not called, `1`,`2`,… call count.

| nr | syscall | echo | uname | sh | ls | who needs it |
|---:|---|---:|---:|---:|---:|---|
| 59 | execve | 1 | 1 | 1 | 1 | loader (all runs; see the `execve`/`elf_exec` note in §8) |
| 158 | arch_prctl | 1 | 1 | 1 | 1 | all runs — `ARCH_SET_FS` TLS base |
| 218 | set_tid_address | 1 | 1 | 1 | 1 | all runs — benign; returns tid |
| 102 | getuid | 1 | 1 | 1 | 1 | all runs — benign (returns 1000) |
| 104 | getgid | 1 | 1 | 1 | 1 | all runs — benign (returns 1000) |
| 14 | rt_sigprocmask | 6 | 6 | 7 | 6 | all runs — benign for these applets |
| 106 | setgid | 1 | 1 | 1 | 1 | all runs — benign no-op |
| 105 | setuid | 1 | 1 | 1 | 1 | all runs — benign no-op |
| 231 | exit_group | 1 | 1 | 1 | 1 | all runs — process termination |
| 12 | brk | 2 | - | 2 | 2 | echo/sh/ls — `-ENOSYS` tolerated (mmap fallback) |
| 9 | mmap | 2 | - | 5 | 4 | echo/sh/ls — **required** (anon RW + MAP_FIXED PROT_NONE) |
| 11 | munmap | 1 | - | - | 2 | echo/ls — `-ENOSYS` tolerated |
| 1 | write | 1 | - | 1 | - | echo/sh output — **required** |
| 20 | writev | - | 1 | - | 2 | uname/ls output — **required for output** |
| 63 | uname | - | 1 | 1 | - | uname output / ash startup — required for full `uname -a` |
| 16 | ioctl | - | 1 | - | 4 | TIOCGWINSZ probe — `-ENOTTY`, optional |
| 13 | rt_sigaction | - | - | 6 | - | `sh` signal setup — benign for simple `sh -c` |
| 4 | stat | - | - | 2 | 1 | sh uses it; **ls requires it** |
| 39 | getpid | - | - | 1 | - | sh — benign |
| 110 | getppid | - | - | 1 | - | sh — benign |
| 2 | open | - | - | - | 1 | **ls requires it** (legacy `open(2)`; not `openat`) |
| 6 | lstat | - | - | - | 27 | **ls requires it** |
| 72 | fcntl | - | - | - | 1 | `F_SETFD`/`FD_CLOEXEC` — benign |
| 217 | getdents64 | - | - | - | 2 | **ls requires it** |
| 3 | close | - | - | - | 1 | benign |

Not called at all (important negative results): `rseq`(334), `set_robust_list`(273),
`futex`(202), `clone`(56)/`fork`(57), `rt_sigreturn`(15), `openat`(257),
`newfstatat`(262), `statx`(332), `prlimit64`(302), `getrandom`(318),
`clock_gettime`(228), `madvise`(28), `mprotect`(10), `arch_prctl` other codes.

That is expected: this is a single-threaded static musl binary whose libc startup is
minimal; musl 1.2.x used by this busybox build does **not** use `rseq` or
`set_robust_list`, and the applets are single-threaded.

---

## 4. Per-run detail (arguments and return values)

Addresses below are from one representative run; stack and `mmap` addresses vary
run-to-run because of ASLR. Stable values (TLS base, flags, masks, sizes) are exact.
All unlisted returns are `0`.

### 4.1 Run 1 — `busybox echo hello` (20 entries)

| # | nr | syscall | count | notable arguments | return |
|---:|---:|---|---:|---|---|
| 1 | 59 | execve | 1 | `path="…/busybox"`, `argv=["…/busybox","echo","hello"]` | 0 |
| 2 | 158 | arch_prctl | 1 | `code=0x1002 (ARCH_SET_FS)`, `addr=0x4fb738` | 0 |
| 3 | 218 | set_tid_address | 1 | `tidptr=0x4fc194` (inside `.tbss`) | `354` (= pid/tid) |
| 4 | 102 | getuid | 1 | — | `1000` |
| 5 | 104 | getgid | 1 | — | `1000` |
| 6,7,9,10,11,13 | 14 | rt_sigprocmask | 6 | `how=0 SIG_BLOCK`, `set→0xfffffffc7fffffff`, `oldset=stack`, `sigsetsize=8`; `how=0 SIG_BLOCK`, `set→0xffffffffffffffff`, `oldset=NULL`; `how=2 SIG_SETMASK`, `set=NULL`, `oldset=NULL`; the pair repeats around `setgid`/`setuid` | 0 ×6 |
| 8 | 106 | setgid | 1 | `gid=1000 (0x3e8)` | 0 |
| 12 | 105 | setuid | 1 | `uid=1000 (0x3e8)` | 0 |
| 14–15 | 12 | brk | 2 | `addr=0` → base; `addr=base+0x2000` | `0x213b000`, `0x213d000` |
| 16 | 9 | mmap | 1 | `addr=0x213b000 len=0x1000 prot=0 (PROT_NONE) flags=0x32 (MAP_PRIVATE\|MAP_FIXED\|MAP_ANONYMOUS) fd=-1 off=0` | `0x213b000` |
| 17 | 9 | mmap | 1 | `addr=0 len=0x1000 prot=3 (PROT_READ\|PROT_WRITE) flags=0x22 (MAP_PRIVATE\|MAP_ANONYMOUS) fd=-1 off=0` | `0x7fefcb8cb000` |
| 18 | 1 | write | 1 | `fd=1 count=6 data="hello\n"` | `6` |
| 19 | 11 | munmap | 1 | `addr=0x7fefcb8cb000 len=0x1000` | 0 |
| 20 | 231 | exit_group | 1 | `status=0` | *(no exit stop; process exit 0)* |

Chronology shows the whole startup contract: TLS, tid, uid/gid probe, the
privilege-drop dance (`SIG_BLOCK`→`setgid`/`setuid`→`SIG_SETMASK`), heap
(`brk`+`mmap`), output, teardown, exit.

### 4.2 Run 2 — `busybox uname -a` (17 entries)

| nr | syscall | count | notable arguments | return |
|---:|---|---:|---|---|
| 59 | execve | 1 | `argv=[…,"uname","-a"]` | 0 |
| 158 | arch_prctl | 1 | `ARCH_SET_FS`, `addr=0x4fb738` | 0 |
| 218 | set_tid_address | 1 | `tidptr=0x4fc194` | `357` |
| 102 | getuid | 1 | — | `1000` |
| 104 | getgid | 1 | — | `1000` |
| 14 | rt_sigprocmask | 6 | same block/restore pattern as echo | 0 |
| 106 | setgid | 1 | `1000` | 0 |
| 105 | setuid | 1 | `1000` | 0 |
| 63 | uname | 1 | `buf=stack` (6 × 65-byte `struct utsname`) | 0 |
| 16 | ioctl | 1 | `fd=1 req=0x5413 (TIOCGWINSZ) arg=stack` | `-25 (ENOTTY)` |
| 20 | writev | 1 | `fd=1 iovcnt=2` | `102` (the full 102-byte `uname -a` line) |
| 231 | exit_group | 1 | `status=0` | — |

Notable: `uname` uses **no heap at all** (no `brk`, no `mmap`); its output is a
stack buffer written with `writev`. The `ioctl(TIOCGWINSZ)` failure is normal
(stdout is a file here, not a tty) and must be answered with `-ENOTTY`.

### 4.3 Run 3 — `busybox sh -c "echo x"` (34 entries)

| nr | syscall | count | notable arguments | return |
|---:|---|---:|---|---|
| 59 | execve | 1 | `argv=[…,"sh","-c","echo x"]` | 0 |
| 158 | arch_prctl | 1 | `ARCH_SET_FS`, `addr=0x4fb738` | 0 |
| 218 | set_tid_address | 1 | `tidptr=0x4fc194` | `359` |
| 102 / 104 | getuid / getgid | 1 / 1 | — | `1000` / `1000` |
| 14 | rt_sigprocmask | 7 | startup block/restore ×6, plus `how=1 SIG_UNBLOCK`, `set→0x300000000`, `sigsetsize=8` | 0 |
| 106 / 105 | setgid / setuid | 1 / 1 | `1000` | 0 |
| 12 | brk | 2 | `0` → `0x829000`; `0x82b000` | base, `0x82b000` |
| 9 | mmap | 5 | `MAP_FIXED\|PROT_NONE` at `0x829000`; four `PROT_READ\|PROT_WRITE` anon mappings of `0x1000`/`0x2000` | `0x829000`, `0x7f…` ×4 |
| 39 | getpid | 1 | — | `359` |
| 13 | rt_sigaction | 6 | see §5.4 | 0 ×6 |
| 110 | getppid | 1 | — | `358` |
| 63 | uname | 1 | `buf=stack` | 0 |
| 4 | stat | 2 | `path="/mnt/g/project/rudy-lang"` (cwd at launch), `path="."` | 0, 0 |
| 1 | write | 1 | `fd=1 count=2 data="x\n"` | `2` |
| 231 | exit_group | 1 | `status=0` | — |

`sh -c "echo x"` is fully builtin: it never forks/execs `echo` (no `clone`/`fork`,
no second `execve`). The `stat` calls are ash's cwd/`$PWD` initialisation; the
signal calls are ash's SIGCHLD/SIGINT/SIGQUIT setup.

### 4.4 Run 4 — `busybox ls /` (61 entries)

| nr | syscall | count | notable arguments | return |
|---:|---|---:|---|---|
| 59 | execve | 1 | `argv=[…,"ls","/"]` | 0 |
| 158 | arch_prctl | 1 | `ARCH_SET_FS`, `addr=0x4fb738` | 0 |
| 218 | set_tid_address | 1 | `tidptr=0x4fc194` | `361` |
| 102 / 104 | getuid / getgid | 1 / 1 | — | `1000` / `1000` |
| 14 | rt_sigprocmask | 6 | startup block/restore | 0 |
| 106 / 105 | setgid / setuid | 1 / 1 | `1000` | 0 |
| 16 | ioctl | 4 | `TIOCGWINSZ (0x5413)` on fd 0 and fd 1 (terminal width probe) | `-25 (ENOTTY)` ×4 |
| 12 | brk | 2 | `0` → `0x1f4d000`; `0x1f4f000` | base, `0x1f4f000` |
| 9 | mmap | 4 | `MAP_FIXED\|PROT_NONE` at brk base; then `PROT_READ\|PROT_WRITE` anon `0x2000` (getdents buffer) and `0x1000` | `0x1f4d000`, `0x7f…` ×3 |
| 4 | stat | 1 | `path="/"` | 0 |
| 2 | open | 1 | `path="/"`, `flags=0x98000 = O_RDONLY\|O_LARGEFILE\|O_DIRECTORY\|O_CLOEXEC`, `mode=0` | `4` |
| 72 | fcntl | 1 | `fd=4 cmd=2 (F_SETFD) arg=1 (FD_CLOEXEC)` | 0 |
| 217 | getdents64 | 2 | `fd=4 buf=<0x2000 mmap> count=2048` | `776` (first batch), `0` (EOF) |
| 6 | lstat | 27 | one per directory entry, paths `/mnt`, `/lib64`, `/init`, `/bin`, `/lib`, `/srv`, `/sbin.usr-is-merged`, `/sbin`, `/sys`, `/dev`, `/proc`, `/media`, `/root`, `/snap`, `/boot`, `/nix`, `/lost+found`, `/lib.usr-is-merged`, `/run`, `/tmp`, `/Docker`, `/home`, `/var`, `/bin.usr-is-merged`, `/opt`, `/etc`, `/usr` | 0 ×27 |
| 3 | close | 1 | `fd=4` | 0 |
| 11 | munmap | 2 | `0x2000` getdents buffer, `0x1000` | 0 |
| 20 | writev | 2 | `fd=1 iovcnt=2` | `7`, `165` (172 bytes total output) |
| 231 | exit_group | 1 | `status=0` | — |

Critical observations:

* `ls` uses the **legacy** path: `open(2)`, `stat(4)`, `lstat(6)`, `getdents64(217)`.
  It does **not** use `openat(257)`, `newfstatat(262)`, `fstat(5)`, or `statx(332)`.
* `getdents64` fills a buffer that came from an anonymous `mmap` page, and the
  kernel is expected to write Linux `struct linux_dirent64` records into it.
* A plain (non-`-l`) `ls` still `lstat()`s every entry.
* Output goes through `writev` with two iovecs.

---

## 5. Notable ABI details (exact values)

### 5.1 TLS — `arch_prctl(ARCH_SET_FS)`

Every run starts (right after `execve`) with:

```
arch_prctl(0x1002 /* ARCH_SET_FS */, 0x4fb738) = 0
```

`0x4fb738` is **inside the executable's own last `PT_LOAD`** (`0x4f7450`+), i.e. the
static musl TLS block (`.tdata`/`.tbss`). `set_tid_address(0x4fc194)` uses a nearby
address in the same image. So:

* the kernel must implement `arch_prctl` with `ARCH_SET_FS = 0x1002` and actually
  load the FS base (x86-64 `IA32_FS_BASE`, MSR `0xC0000100`);
* the FS base must be preserved across every syscall and interrupt, and restored on
  context switch if more than one user task exists;
* `set_tid_address` must at least return a value and must not require real robust
  futex machinery for this binary.

If `arch_prctl` returns `-ENOSYS`, busybox **crashes with SIGSEGV** (probe in §6).

### 5.2 Heap — `brk` + `mmap`

musl's allocator (mallocng) does:

1. `brk(0)` to read the current program break;
2. `brk(new)` to grow it;
3. `mmap(brk_base, 0x1000, PROT_NONE, MAP_PRIVATE|MAP_FIXED|MAP_ANONYMOUS, -1, 0)`;
4. `mmap(0, 0x1000|0x2000, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)`
   for the actual allocation that holds the stdio buffer / directory buffer.

Observed `MAP_FIXED` call in every echo/sh/ls run:

```
mmap(addr=<brk base>, len=0x1000, prot=PROT_NONE,
     flags=MAP_PRIVATE|MAP_FIXED|MAP_ANONYMOUS (0x32), fd=-1, off=0) = <brk base>
```

The `brk` base is randomized by Linux per run (`0x213b000`, `0x829000`, `0x1f4d000`
in these traces), which is why the fixed mapping address varies.

**A seccomp probe proved that failing that MAP_FIXED call with `-ENOMEM` is
harmless**: echo, `sh -c "echo x"` and `ls /` all still produced correct output
and exit 0 (see §6.3). So a kernel that rejects `MAP_FIXED` the way current RudyOS
does is not an immediate blocker — but a Linux-compatible `MAP_FIXED` (map exactly
there, replacing whatever was there) is the long-term contract musl expects.

`munmap` and `brk` failures are also tolerated (probe: `-ENOSYS` still produced
correct output), *provided* anonymous `mmap` works.

### 5.3 Signals — masks

`rt_sigprocmask` is called 6–7 times by every applet. Exact argument sets:

```
how=0 SIG_BLOCK   set -> {0xfffffffc7fffffff}  oldset=stack  sigsetsize=8
how=0 SIG_BLOCK   set -> {0xffffffffffffffff}  oldset=NULL   sigsetsize=8
how=2 SIG_SETMASK set=NULL                     oldset=NULL   sigsetsize=8
```
(the block/restore pair is executed once around `setgid` and once around `setuid`;
`sh` additionally does `how=1 SIG_UNBLOCK`, `set -> {0x0000000300000000}`).

Requirements this imposes:

* `sigsetsize` is exactly **8**; reject nothing for the RT bits in these masks.
* Masks include signals 1–31 and 35–64 (`0xfffffffc7fffffff`) and the all-ones
  value; the kernel must not return `-EINVAL` merely because `SIGKILL`/`SIGSTOP`
  bits are present. Linux silently ignores unblockable bits.
* For these applets the calls only need to succeed (`0`); actual masking can be
  lazy because no signal is delivered during the runs (no `rt_sigreturn`).

### 5.4 `rt_sigaction` (`sh` only)

Six calls: three "get" (`act=NULL`, `oldact` non-NULL) and three "set":

```
sig=17 SIGCHLD act={handler=0x44140b, flags=0x04000000 SA_RESTORER,
                    restorer=0x4b4edc, mask=0xfffffffc7fffffff} oldact=NULL  -> 0
sig=2  SIGINT  act=NULL oldact=stack                                          -> 0
sig=2  SIGINT  act={handler=0x44140b, flags=SA_RESTORER,
                    restorer=0x4b4edc, mask=0xfffffffc7fffffff}              -> 0
sig=3  SIGQUIT act=NULL oldact=stack                                          -> 0
sig=3  SIGQUIT act={handler=0x1 SIG_IGN, flags=SA_RESTORER,
                    restorer=0x4b4edc, mask=0xfffffffc7fffffff}              -> 0
sig=15 SIGTERM act=NULL oldact=stack                                          -> 0
```

`sigsetsize=8` every time; the kernel `struct sigaction` layout is
`{handler, flags, restorer, mask}` (32 bytes) — the values above are exactly what
was in the tracee's memory and match that layout. Because `SA_RESTORER` is set,
the kernel **must use the supplied `restorer` pointer (`0x4b4edc`)** when it invokes
a handler; it must not synthesize a restorer trampoline on the user stack.

### 5.5 Output — `write` vs `writev`

* `echo`/`sh` use `write(1, buf, n)`; the buffer can live in a freshly `mmap`ed page
  (e.g. `0x7f…3040`, offset `0x40` into the page).
* `uname`/`ls` use `writev(1, iov, 2)` and expect a **correct iovec walk**
  (102 bytes for `uname -a`; 7 + 165 bytes for `ls /`).

### 5.6 `ioctl`

Only `TIOCGWINSZ` (`req=0x5413`) on fds 0/1, expecting failure `-ENOTTY (-25)` when
stdout is not a terminal. It is used to decide column widths; failure is normal and
must not crash the kernel. Returning `-ENOSYS` instead is also tolerated (probe).

---

## 6. Classification: required vs. optional (empirical)

### 6.1 REQUIRED-FOR-ECHO (ranked — worst failures first)

`busybox echo hello` must produce `hello\n` and exit 0. Ranked by "how badly does
the failure hurt", with the measured evidence:

| Rank | syscall | nr | Why it is required | Measured failure if denied |
|---:|---|---:|---|---|
| 1 | `execve` | 59 | Load/launch the static ELF image. In RudyOS this may be the kernel-side loader instead of a syscall (see §7). | process would not start |
| 2 | `arch_prctl` | 158 | `ARCH_SET_FS` loads the static TLS base `0x4fb738`; musl touches `%fs` immediately. | `SIGSEGV`, killed rc 139 |
| 3 | `mmap` | 9 | anonymous RW page for the stdio buffer (and `MAP_FIXED` PROT_NONE reservation); must return real zeroed user memory. | `echo: out of memory`, rc 1 |
| 4 | `write` | 1 | writes `hello\n` (6 bytes) to fd 1. | no output, rc 1 |
| 5 | `exit_group` (or `exit`) | 231 | terminate with status 0. `exit_group=-ENOSYS` falls back to `exit(60)`, which works, so at least one of the two must exist. | without both: no clean exit |

Called but **`-ENOSYS`-harmless for echo** (probes all printed `hello`, rc 0):

| syscall | nr | calls | note |
|---|---:|---:|---|
| `rt_sigprocmask` | 14 | 6 | masking ignored; no signal delivered |
| `set_tid_address` | 218 | 1 | return value unused (real kernel returns tid) |
| `getuid`, `getgid` | 102, 104 | 1 each | only used to decide privilege drop |
| `setuid`, `setgid` | 105, 106 | 1 each | no-op drop (same uid); error ignored |
| `brk` | 12 | 2 | musl falls back to `mmap` when `brk` fails |
| `munmap` | 11 | 1 | free failure ignored |

So the *minimum* ABI for `busybox echo hello` is:

```
execve, arch_prctl(ARCH_SET_FS), mmap(anon RW), write, exit_group|exit
```

Everything else the applet calls can return `-ENOSYS` (or a benign value) without
changing its output or exit code — measured, not assumed.

### 6.2 REQUIRED-FOR-UNAME

`busybox uname -a` needs:

| syscall | nr | role | denial result |
|---|---:|---|---|
| `execve` | 59 | load | — |
| `arch_prctl` | 158 | TLS | (would SIGSEGV, as for echo) |
| `uname` | 63 | fills `struct utsname` (6 × 65 bytes) | rc 0 but prints only `Linux` (degraded) |
| `writev` | 20 | output | rc 0, **no output** (degraded silently) |
| `exit_group`/`exit` | 231/60 | exit | — |

Tolerated: `rt_sigprocmask`, `set_tid_address`, `getuid`, `getgid`, `setuid`,
`setgid`. **Optional:** `ioctl` — it is `TIOCGWINSZ` and `-ENOTTY`/`-ENOSYS` both
produce the full correct output. `uname` uses no heap (no `brk`, no `mmap`).

### 6.3 REQUIRED-FOR-SH / LS

`busybox sh -c "echo x"` (34 syscalls) — the simple builtin path:

| requirement | syscalls | evidence |
|---|---|---|
| must not fail | `execve`, `arch_prctl`, `mmap` (ENOMEM is fatal: `sh: out of memory`, rc 1), `write`, `exit_group`/`exit` | probe |
| called, benign if `-ENOSYS` | `rt_sigprocmask` (7), `rt_sigaction` (6), `stat` (2), `getpid`, `getppid`, `uname`, `brk`, `getuid/getgid/setuid/setgid`, `set_tid_address` | probe: `sh -c "echo x"` still prints `x`, rc 0 for every one of these |
| not called | `open`, `lstat`, `getdents64`, `fcntl`, `ioctl`, `munmap` | trace |

`busybox ls /` (61 syscalls) — needs the legacy directory path:

| requirement | syscalls | denial result |
|---|---|---|
| must not fail | `execve`, `arch_prctl`, `mmap` | `ls: out of memory`, rc 1 when mmap denied |
| **required** | `open(2)` with `/` | `ls: can't open '/': Function not implemented`, rc 1 |
| **required** | `stat(4)` | `ls: /: Function not implemented`, rc 1 |
| **required** | `lstat(6)` | `ls: /mnt: Function not implemented`, … rc 1 |
| **required for any output** | `getdents64(217)` | rc 0 but **empty output** (silent failure) |
| **required for output** | `writev(20)` | rc 0, no output |
| required for exit | `exit_group`/`exit` | — |
| optional/benign | `fcntl(72)` (`FD_CLOEXEC`), `ioctl(16)` (`-ENOTTY`), `close(3)`, `munmap(11)`, `brk(12)`, `rt_sigprocmask(14)`, uid/gid family, `set_tid_address` | full 172-byte listing, rc 0 in every probe |

### 6.4 OPTIONAL — measured ENOSYS tolerance matrix

Baseline runs never returned `-ENOSYS` for any of the 25 observed syscalls; the only
nonzero return was `ioctl = -25 (ENOTTY)`, which is correct Linux behaviour. The
"optional" column below comes from the seccomp denial probes, which force the
selected syscall (and only it) to return `-ENOSYS`:

| denied syscall | target command | rc | output | verdict |
|---|---|---:|---|---|
| `setuid` | `echo hello` | 0 | `hello` | harmless |
| `setgid` | `echo hello` | 0 | `hello` | harmless |
| `getuid` | `echo hello` | 0 | `hello` | harmless |
| `getgid` | `echo hello` | 0 | `hello` | harmless |
| `rt_sigprocmask` | `echo hello` | 0 | `hello` | harmless |
| `munmap` | `echo hello` | 0 | `hello` | harmless |
| `set_tid_address` | `echo hello` | 0 | `hello` | harmless |
| `brk` | `echo hello` | 0 | `hello` | harmless (mmap fallback) |
| `exit_group` | `echo hello` | 0 | `hello` | harmless (falls back to `exit(60)`, seen in trace) |
| `mmap` | `echo hello` | 1 | — (`echo: out of memory`) | **required** |
| `arch_prctl` | `echo hello` | 139 (SIGSEGV) | — | **required** |
| `write` | `echo hello` | 1 | — | **required** |
| `ioctl` | `uname -a` | 0 | full line | optional |
| `writev` | `uname -a` | 0 | empty | required for output |
| `uname` | `uname -a` | 0 | `Linux` only | required for full output |
| `rt_sigaction` | `sh -c "echo x"` | 0 | `x` | benign for builtins |
| `rt_sigprocmask` | `sh -c "echo x"` | 0 | `x` | benign |
| `stat` | `sh -c "echo x"` | 0 | `x` | benign for builtins |
| `getpid` / `getppid` | `sh -c "echo x"` | 0 | `x` | benign |
| `uname` | `sh -c "echo x"` | 0 | `x` | benign |
| `brk` | `sh -c "echo x"` | 0 | `x` | benign |
| `mmap` | `sh -c "echo x"` | 1 | — (`sh: out of memory`) | **required** |
| `write` | `sh -c "echo x"` | 1 | — | **required** |
| `lstat` | `ls /` | 1 | — (`ls: /mnt: Function not implemented`) | **required** |
| `open` | `ls /` | 1 | — (`ls: can't open '/'`) | **required** |
| `stat` | `ls /` | 1 | — (`ls: /: Function not implemented`) | **required** |
| `getdents64` | `ls /` | 0 | empty | **required for output** |
| `mmap` | `ls /` | 1 | — (`ls: out of memory`) | **required** |
| `writev` | `ls /` | 0 | empty | required for output |
| `fcntl` | `ls /` | 0 | full 172 bytes | optional |
| `ioctl` | `ls /` | 0 | full listing | optional |
| `close` | `ls /` | 0 | full listing | optional |
| `munmap` | `ls /` | 0 | full listing | optional |
| **`mmap_fixed`** (only `MAP_FIXED` mmaps get `-ENOMEM`) | `echo`, `sh -c "echo x"`, `ls /` | 0 | correct output | tolerated |

Example trace proving the `exit_group` fallback:

```
EXIT      22 nr=231 exit_group             ret=-38 (ENOSYS)
ENTRY     23 nr= 60 exit                   ... status=0
```

### 6.5 What "returns ENOSYS harmlessly" means for RudyOS

A syscall may be stubbed with `-ENOSYS` only if it is in the "harmless"/"benign"
rows above. The strict minimal sets are:

* **echo**: `execve`, `arch_prctl(SET_FS)`, `mmap`, `write`, `exit_group|exit`.
* **uname**: `execve`, `arch_prctl(SET_FS)`, `uname`, `writev`, `exit_group|exit`.
* **sh (builtins)**: `execve`, `arch_prctl(SET_FS)`, `mmap`, `write`, `exit_group|exit`.
* **ls**: `execve`, `arch_prctl(SET_FS)`, `mmap`, `open`, `stat`, `lstat`,
  `getdents64`, `writev`, `exit_group|exit`.

Everything else above can be a stub that returns `0`, a benign value, or `-ENOSYS`
without breaking these four commands.

---

## 7. "Needs real memory / TLS / signals" notes

* **Real memory:** `mmap` must return actual, zeroed, user-writable pages that the
  program can write (`write` reads its buffer from that page) and that `getdents64`
  can fill. `brk` can be a stub **only because** `mmap` works (musl's allocator
  falls back). File syscalls (`open`, `stat`, `lstat`, `getdents64`) must copy
  results to/from real user pointers, range-checked — the buffers are on the user
  stack or in `mmap`ed pages.
* **Real TLS:** `arch_prctl(ARCH_SET_FS, 0x4fb738)` must set the FS base and keep it
  across syscalls/interrupts. The value points inside the ELF image's static TLS
  block; it is not a kernel-allocated address. Without it, SIGSEGV.
  `set_tid_address(0x4fc194)` points into the same block; it only needs to return
  something sane for this binary.
* **Real signals:** none of the four baseline commands needs signal *delivery* (no
  `rt_sigreturn`, no signal is delivered). `sh` installs handlers (SA_RESTORER +
  restorer `0x4b4edc`, masks `0xfffffffc7fffffff`), but for a one-shot builtin a
  kernel that stores handlers without delivering them still works (probe:
  `rt_sigaction`/`rt_sigprocmask` = `-ENOSYS` is tolerated by `sh -c "echo x"`).
  A shell that actually handles SIGCHLD/SIGINT and job control will need real
  handler storage, real masks and real delivery/`rt_sigreturn`.
* **Stack / argv:** the applet gets `argv` and a normal user stack; `execve` must
  pass argc/argv/envp the Linux way. No auxiliary vector (`AT_*`) is observed being
  read by this static binary, but a real `execve` should build one anyway.

---

## 8. Comparison with the current RudyOS ABI (read-only review of `os/kernel/syscall.c`)

The kernel dispatch in `os/kernel/syscall.c` currently handles (directly or as a
stub) these numbers from the measured set: `write(1)`, `read(0)`, `open(2)`,
`close(3)`, `fstat(5)`, `lseek(8)`, `mmap(9)`, `munmap(11)`, `brk(12)`,
`rt_sigaction(13)`, `rt_sigprocmask(14)`, `rt_sigreturn(15)`, `ioctl(16)`,
`readv(19)`, `writev(20)`, `getpid(39)`, `getppid(110)`, `uname(63)`, `getcwd(79)`,
`gettimeofday(96)`, `getrlimit(97)`, `getuid(102)`, `getgid(104)`, `setuid(105)`,
`setgid(106)`, `geteuid(107)`, `getegid(108)`, `sigaltstack(131)`, `arch_prctl(158)`,
`gettid(186)`, `set_tid_address(218)`, `clock_gettime(228)`, `exit_group(231)`,
`openat(257)`, `newfstatat(262)`, `set_robust_list(273)`, `prlimit64(302)`,
`getrandom(318)`, `rseq(334, returns -ENOSYS)`, `kill(62)`, `exit(60)`,
`nanosleep(35)`, `sched_yield(24)`. Everything else returns `-ENOSYS`.

### 8.1 Missing from the dispatch (measured as needed above)

| nr | syscall | needed by | consequence today |
|---:|---|---|---|
| 59 | `execve` | launching/`sh` external commands | no userland `exec`; only the kernel's internal `elf_exec()` path exists (`os/kernel/elf.c`, called from `kernel/main.c`) |
| 4 | `stat` | `ls`, `sh` | `ls /` fails: `ls: /: Function not implemented` |
| 6 | `lstat` | `ls` | `ls /` fails on every entry |
| 217 | `getdents64` | `ls` | `ls` exits 0 with **empty output** (silent) |
| 72 | `fcntl` | `ls` `FD_CLOEXEC` | benign: `ls` still works — optional |

### 8.2 Semantic gaps / risks in existing handlers

* `sys_rt_sigaction`, `sys_rt_sigprocmask`, `sys_sigaltstack` are stubs that return
  0 and zero the `old*` buffers; there is no handler storage or delivery. Fine for
  these four commands, insufficient for a real shell (job control, `trap`, Ctrl-C).
  When implemented, honour `SA_RESTORER` + `sa_restorer` (busybox passes
  `flags=0x04000000`, `restorer=0x4b4edc`) and accept `sigsetsize=8`.
* `arch_prctl` handles only `ARCH_SET_FS`/`ARCH_GET_FS`, writing `IA32_FS_BASE`
  (`MSR 0xC0000100`). The comment "the kernel never uses %fs" is only true for a
  single user task; if multiple user processes/threads are scheduled, FS base must
  be saved/restored per task or busybox apps will corrupt each other's TLS.
* `sys_mmap` ignores `prot`, supports only anonymous mappings (busybox only uses
  those here), window `0x02000000..0x04000000`, 32 slots, `MAP_FIXED` accepted only
  for an exactly matching existing slot. The MAP_FIXED rejection is **harmless**
  (probe §6.4). Two real risks: (a) `g_mmap_next` only grows — `munmap` frees the
  slot but not the address space, so repeated applet runs will exhaust the 32 MiB
  window; (b) returning `PROT_NONE` mappings as fully readable/writable is a
  correctness/security deviation but does not break busybox.
* `sys_brk` only accepts `0x01000000..0x02000000`; if busybox asks beyond, it
  returns the old break (failure). Probe shows `brk` failure is fine because musl
  falls back to `mmap`, but the current 16–32 MiB heap cap is small.
* `getpid`, `gettid`, `getppid`, `set_tid_address` all return `1`; `getuid`/`getgid`
  return `0`; `setuid`/`setgid` etc. return `0`. These are accepted by busybox
  (it only compares ids / drops privileges), but `set_tid_address` should return the
  real tid and `getpid` the real pid for correctness.
* `ioctl` always returns `-ENOTTY`: exactly what `uname`/`ls` expect for
  `TIOCGWINSZ`. Good as-is for these applets.
* `uname`, `writev` (full iovec walk), `fstat`, `newfstatat` are implemented and
  satisfy the measured contract. Note busybox does **not** use `newfstatat`/`openat`
  here, so having only the `*at` variants is not enough for `ls`.

### 8.3 What looks impossible with the current ABI

1. **`ls /` as a working command** — not just a syscall gap: `ramfs` is a flat file
   table (`ramfs_open`/`ramfs_lookup` by full path string), has no directory
   objects, no `/` entry, and no userland enumeration API (only kernel-internal
   `ramfs_count()`/`ramfs_name()`). So even after adding `stat`/`lstat`/`getdents64`
   to the dispatch, `open("/")` must succeed and the filesystem must synthesize
   directory entries. This needs VFS/ramfs directory work, not just syscall stubs.
2. **`execve` / running a command from a shell** — there is no `SYS_execve` in the
   dispatch; the kernel only calls `elf_exec()` itself from `kernel/main.c`. A real
   `busybox sh` that runs a non-builtin command execs it: an extra trace of
   `busybox sh -c "ls /"` shows the shell doing a second
   `execve("/usr/bin/ls", ["ls","/"], envp)` (the exec'd program was the host's
   glibc `ls`, which is why that trace is excluded from the counts above). Without
   `execve`, only builtins and the fixed kernel-launched applet work.
3. **Loading the 1,025,960-byte busybox through `ramfs_add()`** — the ramfs copy
   arena is 512 KiB (`RAMFS_ARENA_SIZE`), too small for this binary. The existing
   `ramfs_add_external()` path (referencing an external blob without copying) is the
   viable route; this is an image/loader concern, not a syscall one.
4. **Repeated long-lived applet runs** — the monotonic `g_mmap_next` and the fixed
   16–32 MiB `brk` window will eventually fail after enough `execve`s / applet runs
   in one boot unless the address-space allocator gains free/reuse semantics.
5. Not impossible, but worth knowing: rejecting `MAP_FIXED` with `-ENOMEM` (as the
   current `sys_mmap` does for busybox's guard mapping) is **tolerated** by musl —
   `echo`, `sh -c "echo x"` and `ls /` all still worked in the probe.

---

## 9. Reproduction and limitations

### 9.1 Reproduce

```
wsl -d Ubuntu
cd /mnt/g/project/rudy-lang
gcc -O2 -Wall -Wextra -o /tmp/syscall_trace os/tools/syscall_trace.c

B=/mnt/g/project/rudy-lang/os/build/busybox
D=/mnt/c/Users/USER/AppData/Local/Temp/rudyos_trace
mkdir -p "$D"

/tmp/syscall_trace --out "$D/1_echo.trace"  -- "$B" echo hello
/tmp/syscall_trace --out "$D/2_uname.trace" -- "$B" uname -a
/tmp/syscall_trace --out "$D/3_sh.trace"    -- "$B" sh -c "echo x"
/tmp/syscall_trace --out "$D/4_ls.trace"    -- "$B" ls /

# probe whether a syscall is really needed (forces -ENOSYS for it):
/tmp/syscall_trace --deny mmap       -- "$B" echo hello
/tmp/syscall_trace --deny arch_prctl -- "$B" echo hello
/tmp/syscall_trace --deny lstat      -- "$B" ls /
/tmp/syscall_trace --deny mmap_fixed -- "$B" echo hello
```

### 9.2 Limitations of the measurement

* Only the initial process is traced; `fork`/`clone` children are not followed. For
  the four baseline workloads this is sufficient (single-process applets; the
  builtin `sh -c "echo x"` never forks). A shell running external commands would
  fork; that extra trace is noted in §8.3 and its counts are not used.
* `execve` has no normal syscall-exit stop; the tracer reports the
  `PTRACE_EVENT_EXEC` event and, on this kernel, the following execve exit stop
  (`ret=0`) as well. Exit-stop count is therefore `entries - 1` for every run
  (the last syscall, `exit_group`, never returns).
* Argument strings are best-effort reads of tracee memory; pointers from
  stack/mmap are ASLR-dependent and differ between runs.
* `PTRACE_GET_SYSCALL_INFO` was available on this kernel (`syscall_info=ok`); the
  old-kernel fallback classifier was compiled but not exercised. The tracer needs
  no root and no Yama adjustment here.
* WSL reclaims `/tmp` between tool invocations, so traces were kept on
  `/mnt/c/.../Temp/`; this does not affect the measurements.
