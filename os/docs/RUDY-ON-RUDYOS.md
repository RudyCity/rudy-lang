# Running `.rdy` programs on RudyOS — feasibility (track R)

Status: research note, 2026-12-07. Companion to [APP-COMPAT-ROADMAP.md](APP-COMPAT-ROADMAP.md)
(track A) and [KVM-PLAN.md](KVM-PLAN.md) (track C). This document answers one
question: **can a `.rdy` program be executed by a RudyOS-native interpreter, and
what exactly is missing?** It contains measurements, source references and
explicit anti-claims. Nothing here is a promise. Kernel code is cited by exact
`file:line`; narrative docs (`ARCHITECTURE.md`, `EVIDENCE.md`,
`APP-COMPAT-ROADMAP.md`) by section, because they are edited concurrently.

## 1. Short answer

**Not today, and not by adding one syscall.** No static-build target for the
interpreter exists in the tree, and every artifact on disk is a *dynamically*
linked PIE. A hello-world `.rdy` run is plausibly reachable once a static
`ET_EXEC` blob exists, because the syscall surface a minimal `print(1+1)` needs
is almost entirely implemented already. A *useful* interpreter (imports, files,
threads, sockets) is not a syscall-gap problem: it is the 12–24 engineer-month
ABI track priced in `APP-COMPAT-ROADMAP.md` §A2.

Verdict line: **R1 (minimal interpreter) — plausible, first experiment defined
in §7; R2 (stdlib subset with file I/O) — plausible after a real VFS and a
writable filesystem; R3 (full runtime) — not reachable by adding syscalls to
`os/kernel/syscall.c`, it is the full Linux-ABI track.**

## 2. What the "Rudy runtime" actually is

| Fact | Value | Evidence |
|---|---|---|
| Language impl. | C11 interpreter, from-scratch VM/GC/JIT | `CMakeLists.txt:147` (`RUDY_CORE_SOURCES`), `CMakeLists.txt:441` (`add_executable(rudy … src/tooling/main.c)`) |
| Host libs (POSIX) | `-lm -lpthread -ldl` | `CMakeLists.txt:529` |
| OpenMP | optional `find_package`, falls back to `-Wno-unknown-pragmas` | `CMakeLists.txt:53-58` |
| QuickJS | optional, `RUDY_QUICKJS` ON by default | `CMakeLists.txt:81` |
| Built glibc interpreter | 5,363,184 B, **PIE, dynamically linked** to `/lib64/ld-linux-x86-64.so.2` | `file build-wsl-gcc/rudy` (WSL2, 2026-12-07) |
| Built musl interpreter | 7,995,760 B, **PIE, dynamically linked** to `/lib/ld-musl-x86_64.so.1`, and `NEEDED libgomp.so.1` | `file/readelf -d build-musl-local/rudy` |
| Static musl libc on disk | `libc.a` 9.4 MB + `crt1.o`/`crti.o`/`crtn.o` (musl 1.2.5-r4) | `os/tools/get_musl.sh:12-23`, files under `os/build/bb/musl/root-musl-dev/usr/lib/` |
| Static build target | **does not exist**; no `-static`, no `-no-pie` in any CMake file | `CMakeLists.txt` (grep `static`/`pie`), `os/tools/build.sh` |

Two consequences follow directly:

1. **The existing 5.4 MB / 8.0 MB interpreters cannot run on RudyOS.** A PIE is
   `ET_DYN`, and the loader rejects everything except `ET_EXEC`
   (`os/kernel/elf.c:226`); there is no dynamic linker and no `PT_INTERP` support
   (`elf.c:243-244`).
2. The musl artifact is **not** what its name suggests: it NEEDs `libgomp.so.1`
   (a glibc-side shared library) because the host CMake found OpenMP. A static
   artifact must drop OpenMP (permitted by the fallback at `CMakeLists.txt:53-58`)
   or link a musl-compatible runtime that is not in the tree.

## 3. Measured syscall surface (hello world)

Method: the prebuilt tracer `os/tools/syscall_trace.c` (`/tmp/syscall_trace`,
59,416 B, built in a previous task) was run **on WSL2 5.15.146**, not on RudyOS,
against the existing glibc build. This measures the *host* Linux ABI, which is
the contract the interpreter's libc depends on. It is not a RudyOS measurement.

```
build-wsl-gcc/rudy --version          -> 66 syscall entries, 21 distinct names
build-wsl-gcc/rudy -c 'print(1+1)'    -> 70 syscall entries, 22 distinct names
build-wsl-gcc/rudy -c 'import os; print(os.getcwd())'
                                      -> 71 syscall entries; adds exactly getcwd(1)
```

The first ~54 entries are glibc's `ld.so` (openat of `ld.so.cache`/`libc.so.6`,
17 `mmap`s, 5 `mprotect`s, `pread64`, `fstat`, `rseq`, `set_robust_list`,
`getrandom`, `sched_getaffinity`, `prlimit64`, `access`, `arch_prctl`,
`set_tid_address`). Everything after that is the interpreter itself. For
`-c 'print(1+1)'` the *whole* application-phase trace is 16 entries:

| syscall | count | issued by | RudyOS status |
|---|---:|---|---|
| `rt_sigaction` (13) | 4 | `src/tooling/main.c:1256-1259` | stub, handler discarded (`syscall.c:705-715`) |
| `brk` (12) | 4 | libc heap | implemented (`syscall.c:616-628`), **window collides with image > 2 MiB — see §4.1** |
| `mmap` (9) | 1 | a 0x101000-byte anonymous RW chunk (source not identified) | implemented (`syscall.c:630-678`), ignores `prot`/`fd` |
| `readlink` (89) | 1 | `src/tooling/cli.c:416` (`/proc/self/exe`) | **missing** (falls through to `-ENOSYS`, `syscall.c:1258-1261`) |
| `openat` (257) | 2 | init probes `~/.rudy/init.rdy`, `rudy.config.rdy` (`src/tooling/cli_init.c:103,120`) | implemented; both return `ENOENT` and are tolerated |
| `write` (1) | 2 | `printf` of `2` and `\n` | implemented (`syscall.c:180-201`) |
| `munmap` (11) | 1 | heap teardown | implemented (`syscall.c:680-693`) |
| `exit_group` (231) | 1 | process exit | implemented (`syscall.c:1104-1108`) |

`import os` adds `getcwd` only: `os.getcwd` is a thin `getcwd(2)` wrapper
(`src/stdlib/builtin_os_sys.c:24-31`), and every `os`/`os.path` entry point is a
registered native (`builtin_os_sys.c:419-460`), not a file loaded at import time.
`sys`/`json`/`math`/`re` are the same: compiled-in C natives, zero extra
syscalls to import them. Running a script file instead of `-c` adds
`openat`+`fstat`+`lseek`+`read`+`close` for the source (`rudy /tmp/t.rdy` =
77 entries, measured).

Caveat, stated plainly: **a static musl build was never traced.** musl has a
smaller startup than glibc, but which of the loader-phase names above survive is
an inference, not a measurement. Do not quote the loader column as musl data.

## 4. Gap analysis, per syscall

Legend: **present** = `syscall.c` implements it with real semantics; **stub** =
returns 0 but does not do what Linux does; **missing** = dispatch falls through
to `-ENOSYS`.

### 4.1 Memory and process basics (R1 blockers or near-blockers)

| Need | State | Evidence / consequence |
|---|---|---|
| `arch_prctl(ARCH_SET_FS)` | present | `syscall.c:560-576` writes MSR `0xC0000100`; required by every static binary's TLS |
| `set_tid_address` | stub (returns 1) | `syscall.c:1114-1116`; tolerable |
| `brk` | present but **wrong base for a large image** | `BRK_BASE_ 0x00600000` (`syscall.c:580`), `BRK_LIMIT_ 0x01000000` (`:581`); `sys_brk` maps from `0x600000` upward (`:616-628`). The loader maps segments anywhere in `[0x400000, 0x8000000)` (`elf.c:257`, `rudyos.h:181-182`). A 5–8 MB interpreter image ends at ~`0x900000`, so the first `brk` growth at `0x600000` **overwrites the loaded image**. This silent overlap is the single most likely "mystery crash" of a first attempt. |
| `mmap` | present, narrow | window `0x01000000..0x04000000` = 48 MiB (`syscall.c:582-583`), 32 slots (`:586-587`), and `g_mmap_next` is monotonic — freed slots do not return address space (`:663-667`). Enough for R1; not enough for a long-lived interpreter that re-`mmap`s. |
| `munmap` / `mprotect` | present, partial | `munmap` clears the slot but keeps pages mapped (`:680-693`); `mprotect` ignores `prot` and returns 0 (`:695-701`). Harmless for R1 because `EFER.NXE` is never set (`os/boot/stage2.S:310-313` only sets `LME`), so every page is executable. JIT pages (`src/runtime/jit.c:77,127`) therefore work by accident, with no W^X. |
| `exit_group` / `exit` | present | `syscall.c:1104-1108`; returns through `user_return()` into `elf.c:513` |
| `readlink` | **missing** | `syscall.c:1258-1261`. `cli.c:416-424` guards on `n > 0`, so a failed readlink only drops `sys.path`'s executable-relative entry — degraded, not fatal. `src/runtime/vm_ops_import.c:196` and `src/tooling/skills_cli.c:307,519` use it the same way. |
| stdin | absent | `read(0)` returns 0 unconditionally (`syscall.c:211`). A REPL (`-` input, `rudy` with no args) cannot work; `-c`/script mode can. |

### 4.2 I/O semantics that will bite a working interpreter

| Need | State | Evidence / consequence |
|---|---|---|
| stdout `write` | present, but text only | fd 1/2 go through `kprintf("%s")` with a NUL-terminated 512-byte temp (`syscall.c:186-191`): a write containing `0x00` truncates, and each write is capped at 512 B. Fine for unbuffered `printf`; not a byte-exact pipe. |
| unbuffered stdio | already chosen by the runtime | `setvbuf(stdout, NULL, _IONBF, 0)` at `src/tooling/main.c:1260-1261`, so the 512-byte cap does not corrupt output. |
| `open`/`openat` + `read` | present for flat ramfs | `syscall.c:248-277`, `205-244`; only absolute paths in a 16-entry flat table (`os/include/ramfs.h:12-14`), 16 fds, 512 KiB arena (`os/kernel/ramfs.c:12`). No subdirectories. |
| `stat`/`lstat`/`newfstatat` | present for the synthetic tree | `syscall.c:1156-1158`, `412-443`; `/` and `/apps`/`/bin` are synthesised (`:896-1069`). |
| `getdents64` | present | `syscall.c:1160-1161`, built on the same synthetic tree; one directory cursor (`DIR_FD 19`, `:907`). |
| writable files | **absent** | ramfs has no create/write path by design (`ramfs.c:1-8`, `ramfs.h:38-39`). `rudy format <file>`, `tempfile`, `open(path,"w")`, databases all fail. |
| `ioctl` | `-ENOTTY` always | `syscall.c:814-821`; correct for `TIOCGWINSZ`, so `isatty()` returns false (the runtime forces unbuffered stdio separately, `main.c:1260-1261`). |

### 4.3 Everything an "application" interpreter would need (R3)

None of these exist in the dispatch: `execve`(59), `fork`(57), `clone`(56),
`wait4`(61), `pipe2`(293), `dup`/`dup2`(32/33), `futex`(202), `socket` family
(41-55), `poll`(7)/`select`(23)/`epoll`(232/233), `unlink`(87), `mkdir`(83),
`rename`(82), `readlink`(89), `madvise`(28), `mlock`(149), `sysinfo`(99),
`getrusage`(98), `sched_getaffinity`(204), `clock_getres`(229), and any
`/proc`-backed path. The interpreter's own dynamic-symbol list proves the
features are wired in: `pthread_create/join/mutex/cond`, `fork`, `execve`,
`waitpid`, `popen/system`, `socket/connect/accept/getaddrinfo`, `opendir/readdir`,
`glob`, `realpath`, `mkstemp`, `ftruncate`, `mlock`, `madvise`, `dlopen/dlsym`,
`sysconf`, `getrusage`, `isatty` (imports of `build-wsl-gcc/rudy`, `nm -D -u`).
The runtime also calls `readlink`/`dlopen` for optional native bridges only
(`src/core/dynlib.c:63,106-117`; CUDA/sqlite/ONNX/FFI/Flutter/wgpu), so R1 does
not need `dlopen` at all.

Two runtime features interact with the missing ABI directly:

* **Signals are stubs.** `rt_sigaction` discards the handler (`syscall.c:705-715`),
  `rt_sigprocmask` zeroes old masks (`:717-728`), `rt_sigreturn` returns 0
  (`:1222-1224`), and there is no delivery path. So the interpreter's crash
  handler (`main.c:1256-1259`) never runs: a ring-3 fault is contained by the
  kernel (`128 + vector`, `ARCHITECTURE.md` §12) but the user sees no traceback.
* **No watchdog in the current tree.** `EVIDENCE.md` (v0.3 "Watchdog" bullet) and
  `ARCHITECTURE.md` §12 describe a 3 s user-task watchdog returning code 124;
  grep of `os/kernel/` finds no implementation (only a stale comment at
  `syscall.c:596`). The user task still runs to completion with the shell paused
  (`ARCHITECTURE.md` §9), so a blocking interpreter **hangs the desktop/HTTP
  service**; an R1 experiment must reset the machine, not wait for a timeout.

## 5. Size, loader and RAM questions

* The **448 KiB kernel ceiling** (`os/tools/build.sh:116-119`) is irrelevant to
  the interpreter. Apps are loaded from disk, not linked into `kernel.bin`; the
  current artifact `os/build/kernel.bin` is 326,788 B, i.e. well under it.
* **App slot.** The ATA image is read into physical `0x0C000000`
  (`os/kernel/ata.c:33,89-101`) and registered with `ramfs_add_external()`, which
  references it without copying (`os/include/ramfs.h:22-27`). `image.sh` caps the
  slot at `0x10000000 - 2048*512` ≈ 255 MiB (`os/tools/image.sh:19,72-73`), but
  RAM is 256 MiB (`os/tools/run.ps1:7`), so the real ceiling is ~64 MiB above the
  192 MiB slot load address. A 5–10 MB interpreter fits; a 4 GB model does not.
* **ELF loader limits.** `e_phnum <= 32` and `PT_LOAD` segments `<= 8`
  (`os/kernel/elf.c:64-65`); segments must end below `USER_IMAGE_LIMIT`
  `0x08000000` (`elf.c:257-258`, `rudyos.h:182`) and entry must be `ET_EXEC`
  (`elf.c:226`). A normal static interpreter has 4–6 `PT_LOAD`s and fits.
* **Stack.** 256 KiB at `0x07F00000` (`rudyos.h:184-185`, mapped at `elf.c:475`);
  note the `rudyos.h:184` comment says "127 MiB" but the macro is `0x40000`.
  Deep interpreter recursion may need more (unmeasured).
* **ATA PIO cost.** The 1 MiB busybox takes 2,004 sectors by polling
  (`EVIDENCE.md` v0.3 ATA-PIO bullet); a 5–10 MB image is 10k–20k sectors through the
  same per-sector loop (`ata.c:55-86`) — visibly slower, not broken (unmeasured).
* **Auxv.** The stack builder emits `AT_PAGESZ/AT_ENTRY/[AT_PHDR/PHENT/PHNUM]`
  (`elf.c:414-420`) and `envp[0]=NULL` (`elf.c:433`) — **no `AT_RANDOM`, no
  `AT_HWCAP`, no environment**. musl takes its stack canary from `AT_RANDOM`, so
  the absent tag is a real "why does it abort in `__init_tls`" candidate.

## 6. Staged plan

### R1 — minimal interpreter, no imports (proof of life)

Precondition: one static, non-PIE `ET_EXEC` build of `src/tooling/main.c` +
`RUDY_CORE_SOURCES`, QuickJS off, no OpenMP. Then:

* **Syscalls already sufficient:** `arch_prctl`(`syscall.c:1111`),
  `set_tid_address`(`:1114`), `brk`(`:1142`), `mmap`(`:1145`),
  `munmap`(`:1148`), `write`(`:1082`), `rt_sigaction`(`:1216`),
  `openat`(`:1174`), `exit_group`(`:1105`).
* **Must change in `os/kernel/syscall.c`:** (a) make the `brk` base
  `page_align(<max loaded segment end>)` instead of the constant `0x600000`
  (see §4.1); (b) add `readlink`(89) returning `-ENOENT` or a fake `/bin/rudy`
  so the caller's guard is exercised deliberately rather than through `-ENOSYS`;
  (c) widen the 48 MiB / 32-slot mmap window if a first run hits `ENOMEM`.
* **Expected failure order** if nothing is changed: build is dynamic → loader
  rejects `ET_DYN`; built static-PIE → rejected; built static `ET_EXEC` → `brk`
  stomps the image; then `mmap` window; then a clean `2` + exit 0.

### R2 — stdlib subset (files, paths, json/math/re)

Adds on top of R1: a **real directory tree** (ramfs is flat; `openat` of
`pkg/mod.rdy` fails, `findModuleInSubdirs` uses `opendir`/`stat`:
`src/runtime/vm_ops_import.c:64-104`), a **writable filesystem** for
`format`/`tempfile`/databases, `getenv` with a real environment (today `envp` is
empty, so `HOME`/`RUDY_*` are absent), and a real-time clock (today
`CLOCK_REALTIME` is the monotonic PIT counter, `syscall.c:447-463`, so dates are
1970). Syscalls to add: `readlink`, `mkdir`, `unlink`, `rename`, `ftruncate`,
`fsync`, `utimes`, plus `openat` write modes and a VFS layer — not a stub patch.

### R3 — full runtime

This is "be Linux enough for glibc-level behaviour": sockets, `poll`/`epoll`,
`clone`/`fork`/`execve`/`wait4`, `futex`, pipes, `dup2`, real signals with
`SA_RESTORER`/`rt_sigreturn`, `/proc` stubs, `sysinfo`/`getrusage`, `dlopen` over
a writable+executable filesystem, and a TCP stack with more than one connection
(today `net.c` is one-connection polled, `ARCHITECTURE.md` §4.2). That is the
same work `APP-COMPAT-ROADMAP.md` §A2 prices at 12–24 engineer-months; it does
not become smaller because the client is an interpreter instead of a C program.

## 7. First experiment that would prove R1

1. Build a static script-free interpreter with the local musl `libc.a`:
   `cmake -B build-musl-static -DRUDY_QUICKJS=OFF
   -DCMAKE_C_FLAGS="-static -no-pie -O2 -s"` (no musl `CC` wrapper is in the
   tree; `os/tools/get_musl.sh` only fetches `libc.a` + crt files).
2. Verify: `file` says "statically linked", `readelf -h` says `EXEC`, no
   `PT_INTERP`, `e_phnum <= 32`, `<= 8` `PT_LOAD`s.
3. Put it in the app slot (`os/tools/image.sh --app <blob>`, slot 0x0C000000,
   ≤64 MiB) and have the shell's `run /bin/rudy` path pass `-c 'print(1+1)'`
   (`elf_exec_argv`, `os/kernel/elf.c:523-534`, already accepts argv).
4. **Pass criterion**, read from the serial log: `[user] exec /bin/rudy
   entry=…`, then a line containing `2`, then `[user] exited code=0`. Nothing
   weaker counts as "Rudy runs .rdy".

If step 4 fails, the next step is the `brk`/image-overlap fix from §4.1, not a
rewrite of the interpreter.

## 8. What must not be claimed

* That `.rdy` programs run on RudyOS today. They do not; no static interpreter
  exists, and no interpreter blob has ever been passed to `elf_exec()`.
* That the 5.4 MB `build-wsl-gcc/rudy` or 8.0 MB `build-musl-local/rudy` "just
  needs to be copied to the disk image". Both are PIE + dynamic; the loader
  rejects `ET_DYN` (`elf.c:226`) and there is no `ld.so`.
* That the 448 KiB kernel limit is a problem. It is not: apps load from
  `0x0C000000`, not into `kernel.bin`.
* That the syscall trace in §3 was taken on RudyOS. It was taken on WSL2
  against the glibc build; the musl-static column is inference.
* That "hello world prints `2`" implies imports/files/threads/sockets work (each is
  a listed gap), or that a run is time-bounded: the 3 s watchdog in `EVIDENCE.md`
  (v0.3 bullet) is absent from the current source, so a hung interpreter hangs
  the kernel shell loop.

## R1 experiment, 2026-12-07 — static musl interpreter builds and starts

Work done:

* `os/tools/build_rdy_static.sh` builds a **fully static (musl) Rudy
  interpreter** from the repo's own sources: 275 translation units + bundled
  QuickJS (with the JS std/os helpers replaced by no-op stubs, since RudyOS
  only needs the language runtime). Result:
  `ELF 64-bit LSB executable, x86-64, statically linked`, **5,182,144 bytes**.
* Native sanity run (WSL): a script with `print(1 + 1)` and
  `print("hello from static rudy")` prints `2` and `hello from static rudy`,
  exit 0; `--version` reports `Rudy 7.256.1 (Linux x86_64)`.
* RudyOS integration attempt (experiment, reverted before commit): the image
  gained a second app slot (`--app2`, LBA 8192, loaded by `ata_load_second_app`
  into `0x0D000000`), the kernel registered it as `/bin/rudy` plus an embedded
  `/apps/hello.rdy`, and ran `rudy /apps/hello.rdy` in ring 3. Serial evidence:

  ```
  [user] exec /bin/rudy entry=0x4024a9 (pid 20 cr3=c00000)
  Out of memory in Rudy runtime!
  demo        : rudy static script exit=1
  ```

  So the static interpreter **loads from disk and starts** (correct entry point,
  own address space), but its allocator gives up immediately.

Root cause of the failure, as far as the experiment got:

* The static binary's last LOAD has `memsz 0x13b0108` — a **20.7 MB BSS**, so
  the image spans vaddr `0x400000..~0x1B66000` and needs a heap after it. The
  kernel's brk window used to start at a fixed 6 MiB (inside that image), which
  corrupted the interpreter; making the brk base image-relative worked, but the
  resulting user heap window overlapped the kernel's **frame-pool identity-map
  range** (frames live at 16..160 MiB of physical/virtual address). Once user
  vaddrs overlapped that range, kernel accesses to frames were shadowed, and
  task-table corruption appeared (`[fork] no task slot`, busybox `can't fork`).
* The correct fix is an **alias window for kernel frame access** (e.g. map
  physical RAM at a high virtual base such as `0xF0000000` in every page space
  and have the kernel touch frames through it), so user vaddr ranges and the
  physical frame pool may overlap freely. That is a paging-layer change and was
  not attempted in this round; the experiment was reverted to keep the tree
  buildable.

What remains for a real "`.rdy` runs on RudyOS" claim: (a) the alias window +
per-process heap layout above, (b) re-integration of the second app slot and
`/bin/rudy`, (c) a script that needs only the syscalls RudyOS implements
(R1: no imports, no threads), (d) e2e assertions on the expected stdout. Until
those exist, the honest status is: **static Rudy interpreter builds and starts,
but has not yet completed a script on RudyOS.**
## Round-7 update (2026-12-07): task table relocated, executor still blocked

Two kernel fixes landed while chasing the static-Rudy run:

1. **Task table moved out of the low BSS.** The `Task` array had grown to ~21 KiB
   (v0.5 signal state) and lived around `0x9EA20`, i.e. right under the
   `0xA0000..0xBFFFF` legacy VGA aperture. Something in the current workspace
   writes that aperture (the symptom was `g_tasks[3..7]` filled with a repeating
   32-bit colour value), which corrupted every task slot above the third and made
   `fork()` fail with ENOMEM. `g_tasks` now lives in the `.kernel_data` NOLOAD
   section at 2 MiB (`linker.ld` already had the section; `sched.c` now uses it).
   After the move the full e2e suite is green again (42 PASS / 1 SKIP / 0 FAIL).
2. **Per-process heap window** now starts right after the loaded image and ends
   at the frame-pool base (64 MiB); the 2 MiB frame pool was moved to
   `[64 MiB, 192 MiB)`. Large images (the 27 MB static Rudy layout) therefore
   fit without any user virtual address overlapping a frame.

With those fixes the static Rudy interpreter loads from LBA 8192, is exec'd at
`0x4024a9` in its own address space, and starts running; it still aborts in its
allocator (`Out of memory in Rudy runtime!`). The trace at that point shows the
first post-exec `mmap`/`brk` calls failing because `paging_walk()` on the
process CR3 reads an **empty PML4[0] entry**. The image itself is mapped and
executes, so the space is valid at entry; the top-level entry is observed as
zero later, i.e. either the PML4 frame read is not the live table for that CR3
or the table is being cleared after `enter_user3`. That is the next concrete
thing to instrument. No claim is made that a `.rdy` program has completed on
RudyOS yet.

## Round 9 (2026-12-07): a .rdy program runs on RudyOS (milestone reached)

Two fixes together made it work:

1. **Kernel physical alias window** (`0x80000000`, above USER_LIMIT and below the
   MMIO BARs). `paging_map_phys()` now converts every physical frame/page-table
   address the kernel touches, so a process may map the identity address of a
   frame to its own data. Implemented with a **static** 4 KiB PD (no allocation)
   installed first in `paging_init`, so the allocator chicken-and-egg problem is
   gone; `paging_phys_ptr`/`paging_zero_frame`, the ELF segment/stack copies and
   the fork page copies all go through it.
2. **`.bss` moved out of the legacy VGA/BIOS/ROM-shadow area.** The kernel had
   grown past `0xA0000`: the tail of `.bss` (including `g_current` and ramfs
   state) was being served by VGA memory, which showed up as garbage
   (`ramfs_count()==857120`, #GP in `task_create`, `fork` ENOMEM). `.bss` now
   starts at 1 MiB (NOLOAD, zeroed by `kentry`) and the ramfs arena moved to
   1.25 MiB; `0xC0000..0xFFFFF` is ROM shadow and must stay unused.

Verified serial output in QEMU with the 5,182,144-byte static musl interpreter
loaded from LBA 8192:

```
apps        : /bin/rudy (5182464 bytes from disk)
[user] exec /bin/rudy entry=0x4024a9 (pid 23 cr3=c00000)
2
hello from static rudy
[user] exited code=0
demo        : rudy static script exit=0
```

The script is the embedded `/apps/hello.rdy`:

```python
print(1 + 1)
print("hello from static rudy")
```

`e2e.ps1`/`e2e-linux.sh` assert the markers (`apps : /bin/rudy`,
`[user] exec /bin/rudy entry=`, `demo : rudy static script exit=0`,
`hello from static rudy`). Full suite: **PASS 46 / SKIP 1 / FAIL 0**.

Honest scope: this is the R1 milestone - a script that needs no imports, no
threads, no filesystem and no sockets, run on a static interpreter with the real
Rudy compiler/VM. Imports, `-c` eval, sockets, threads and the rest of the
runtime remain future work (see the earlier gap list).

## Round 10 (2026-12-07): R2 - a .rdy program on the writable disk, with file I/O

Track 3 R2 is verified: the interpreter now runs a `.rdy` script **stored on the
writable RFS volume** (`/disk/rudy_demo.rdy`, created by the kernel through the
RFS API) and that script does its own file I/O through the Linux VFS:

```python
f = open("/disk/hello_out.txt", "w")
f.write("written-by-rudy")
f.close()
print(open("/disk/hello_out.txt").read())
print("rdy-io-ok")
```

Serial evidence (QEMU):

```
[user] exec /bin/rudy entry=0x4024a9 (pid 24 cr3=c04000)
written-by-rudy
rdy-io-ok
[user] exited code=0
demo        : rudy rfs script exit=0
```

So the static Rudy runtime uses open(O_CREAT|O_TRUNC)/write/close/fstat/read
against the RFS-backed `/disk`, and the e2e suite asserts
`demo : rudy rfs script exit=0`, `written-by-rudy` and `rdy-io-ok`
(**PASS 49 / SKIP 1 / FAIL 0**). This closes the "filesystem I/O" gap for the
subset that the kernel implements; imports, threads and sockets remain gaps.

### R2b: the script and its input live on the read-only ext2 volume

The build now puts `demo.rdy` into the ext2 image:

```python
print("ext2-rdy-ok")
print(open("/ext2/hello.txt").read())
```

RudyOS mounts that volume read-only at `/ext2` (VFS integration, not just the
kernel demo) and runs `rudy /ext2/demo.rdy`:

```
[user] exec /bin/rudy entry=0x4024a9 (pid 27 cr3=c00000)
ext2-rdy-ok
Hello from the ext2 volume on RudyOS!
demo        : rudy ext2 script exit=0
```

So the static interpreter opens/reads a script from a read-only filesystem and
then opens/reads another file on the same filesystem through the VFS. e2e
asserts all of it (PASS 54 / SKIP 1 / FAIL 0).

### R3: imports - a sibling module loaded from the writable disk

The kernel seeds two files on the RFS volume and runs the first:

```python
# /disk/lib.rdy
value = 41
def add(a, b):
    return a + b

# /disk/main.rdy
import lib
print(lib.value)
print(lib.add(2, 3))
print("rdy-import-ok")
```

Serial:

```
[user] exec /bin/rudy entry=0x4024a9 (pid 27 cr3=c00000)
41
5
rdy-import-ok
[user] exited code=0
demo        : rudy import script exit=0
```

So Rudy's module loader resolves `import lib` relative to the running script,
reads `/disk/lib.rdy` through the VFS, executes it and binds the module. e2e
asserts `demo : rudy import script exit=0` and `rdy-import-ok`.

### R4: runtime breadth, including directory listing over the VFS

`/disk/breadth.rdy` exercises comprehensions, `sum`, f-strings, exceptions,
`json.dumps`, `math.sqrt`, `sorted` and `os.listdir('/ext2')`:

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

The `listdir` line is notable: Rudy's `os` module enumerates the read-only ext2
volume through the kernel's getdents64 VFS layer, so language-level directory
APIs work on RudyOS. e2e asserts the breadth markers.
