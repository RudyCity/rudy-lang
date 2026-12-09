# RudyOS

**A server-first operating system built from scratch: its own bootloader, its own
x86_64 kernel, its own framebuffer desktop and its own HTTP server.**

RudyOS 0.5.44 boots under QEMU/SeaBIOS from a raw disk image with no Linux,
no GRUB, no libc and no third-party runtime. (Booting on physical hardware is
not verified yet — see [EVIDENCE.md](docs/EVIDENCE.md).) The kernel enters
long mode, sets up paging, drives a 1920×1080 framebuffer desktop, and serves
a live dashboard over TCP/IP on port 80 from inside the kernel. It also drops
two static Linux ELF64 demos into ring 3 at boot and gets them back through a
syscall exit.

> **Status.** 0.5.44 is the current release: ring 3, a Linux syscall ABI, a
> static ELF64 loader and a read-only ramfs are implemented and verified in
> QEMU (`os/tools/e2e-linux.sh`, 191/191 checks, including busybox shell pipelines,
> a real ext2 volume read from disk and a writable RFS on `/disk`).
> Evidence artifacts are in
> [`docs/evidence/`](docs/evidence/) and summarized in
> [`docs/EVIDENCE.md`](docs/EVIDENCE.md). Section 1 records the verified
> **0.1.0** baseline. The **v0.4 process model is done**: cooperative scheduler,
> per-task address spaces (CR3), fork/clone/vfork, execve, wait4 and pipes.
> **v0.5 is released**: real signal delivery (rt_sigaction/kill/rt_sigreturn and
> SIGCHLD), writable storage (RFS + ext2 in-place write + FAT12 read-only) and
> the `.rdy` runtime are verified. The remaining v0.5 items (sockets, futex,
> `/proc`) move to 0.6 — see §8, [`docs/V0.4-PLAN.md`](docs/V0.4-PLAN.md) and
> [`docs/V0.5-PLAN.md`](docs/V0.5-PLAN.md). Release notes for this version:
> [`docs/RELEASE-0.5.0.md`](docs/RELEASE-0.5.0.md) and
> [`docs/RELEASE-0.5.1.md`](docs/RELEASE-0.5.1.md) and
> [`docs/RELEASE-0.5.2.md`](docs/RELEASE-0.5.2.md) and
> [`docs/RELEASE-0.5.3.md`](docs/RELEASE-0.5.3.md) and
> [`docs/RELEASE-0.5.4.md`](docs/RELEASE-0.5.4.md) and
> [`docs/RELEASE-0.5.5.md`](docs/RELEASE-0.5.5.md) and
> [`docs/RELEASE-0.5.6.md`](docs/RELEASE-0.5.6.md) and
> [`docs/RELEASE-0.5.7.md`](docs/RELEASE-0.5.7.md) and
> [`docs/RELEASE-0.5.8.md`](docs/RELEASE-0.5.8.md) and
> [`docs/RELEASE-0.5.9.md`](docs/RELEASE-0.5.9.md) and
> [`docs/RELEASE-0.5.10.md`](docs/RELEASE-0.5.10.md) and
> [`docs/RELEASE-0.5.11.md`](docs/RELEASE-0.5.11.md) and
> [`docs/RELEASE-0.5.12.md`](docs/RELEASE-0.5.12.md) and
> [`docs/RELEASE-0.5.13.md`](docs/RELEASE-0.5.13.md) and
> [`docs/RELEASE-0.5.14.md`](docs/RELEASE-0.5.14.md) and
> [`docs/RELEASE-0.5.15.md`](docs/RELEASE-0.5.15.md) and
> [`docs/RELEASE-0.5.16.md`](docs/RELEASE-0.5.16.md) and
> [`docs/RELEASE-0.5.17.md`](docs/RELEASE-0.5.17.md) and
> [`docs/RELEASE-0.5.18.md`](docs/RELEASE-0.5.18.md) and
> [`docs/RELEASE-0.5.19.md`](docs/RELEASE-0.5.19.md) and
> [`docs/RELEASE-0.5.20.md`](docs/RELEASE-0.5.20.md) and
> [`docs/RELEASE-0.5.21.md`](docs/RELEASE-0.5.21.md) and
> [`docs/RELEASE-0.5.22.md`](docs/RELEASE-0.5.22.md) and
> [`docs/RELEASE-0.5.23.md`](docs/RELEASE-0.5.23.md) and
> [`docs/RELEASE-0.5.24.md`](docs/RELEASE-0.5.24.md) and
> [`docs/RELEASE-0.5.25.md`](docs/RELEASE-0.5.25.md) and
> [`docs/RELEASE-0.5.26.md`](docs/RELEASE-0.5.26.md) and
> [`docs/RELEASE-0.5.27.md`](docs/RELEASE-0.5.27.md) and
> [`docs/RELEASE-0.5.28.md`](docs/RELEASE-0.5.28.md) and
> [`docs/RELEASE-0.5.29.md`](docs/RELEASE-0.5.29.md) and
> [`docs/RELEASE-0.5.30.md`](docs/RELEASE-0.5.30.md) and
> [`docs/RELEASE-0.5.31.md`](docs/RELEASE-0.5.31.md) and
> [`docs/RELEASE-0.5.32.md`](docs/RELEASE-0.5.32.md) and
> [`docs/RELEASE-0.5.33.md`](docs/RELEASE-0.5.33.md) and
> [`docs/RELEASE-0.5.34.md`](docs/RELEASE-0.5.34.md) and
> [`docs/RELEASE-0.5.35.md`](docs/RELEASE-0.5.35.md) and
> [`docs/RELEASE-0.5.36.md`](docs/RELEASE-0.5.36.md) and
> [`docs/RELEASE-0.5.37.md`](docs/RELEASE-0.5.37.md) and
> [`docs/RELEASE-0.5.38.md`](docs/RELEASE-0.5.38.md) and
> [`docs/RELEASE-0.5.39.md`](docs/RELEASE-0.5.39.md) and
> [`docs/RELEASE-0.5.40.md`](docs/RELEASE-0.5.40.md) and
> [`docs/RELEASE-0.5.41.md`](docs/RELEASE-0.5.41.md) and
> [`docs/RELEASE-0.5.42.md`](docs/RELEASE-0.5.42.md) and
> [`docs/RELEASE-0.5.43.md`](docs/RELEASE-0.5.43.md) and
> [`docs/RELEASE-0.5.44.md`](docs/RELEASE-0.5.44.md).

```
   ______           _    ____  _____
  |  _  \_   _  __| |  / __ \/  ___|
  | |_) | | | |/ _` | | |  | \ `--.
  |  _ <| |_| | (_| | | |__| |`--. \
  |_| \_\\__,_|\__,_|  \____/\____/
```

| | |
|---|---|
| **Kernel** | x86_64 long mode, ring 0 + ring 3, no dependencies |
| **Kernel size** | 0.1.0: 32 KB; 0.2.0: 47,812 B; 0.3.0: 321,692 B (629 sectors, padded to 322,048); 0.5.44: 449,884 B (879 sectors, padded to 450,048) |
| **Userland (0.3.0)** | ring 3, `int 0x80` + Linux `syscall`, ELF64 loader with argv/auxv, ramfs, ATA PIO app loading |
| **Boot** | custom MBR stage 1 + real-mode stage 2 (VBE, E820, paging, long mode) |
| **Desktop** | 1920×1080 32bpp framebuffer, dashboard, log console, PS/2 mouse cursor |
| **Network** | Intel e1000 driver + ARP / IPv4 / ICMP / TCP, kernel HTTP server on `:80` |
| **GUI** | local framebuffer dashboard **and** remote web dashboard (same data) |
| **Shell** | `help`, `sysinfo`, `net`, `apps`, `run PATH`, `uptime`, `mem`, `clear`, `echo`, `reboot`, `halt` |

---

## 1. What actually runs today

Verified in QEMU (BIOS/SeaBIOS, 256 MB RAM, e1000 NIC):

* Boot chain: MBR → stage 2 → long mode → kernel banner on COM1 and framebuffer.
* Framebuffer desktop renders and redraws: uptime, memory, network counters,
  service list, log console, mouse cursor.
* `ping 10.0.2.15` equivalent: ICMP echo replies (host → guest).
* `curl http://127.0.0.1:8090/` → **HTTP/1.1 200 OK**, 4,472-byte dashboard.
* `curl http://127.0.0.1:8090/api/status` → JSON telemetry:
  `{"ok":true,"version":"0.1.0","uptime":"0 d 00:00:17","rx":17,"tx":16,"http":1,"mem_mb":255,"net":"10.0.2.15"}`

Those are the recorded 0.1.0 baseline values. The checked-in artifacts are the
current v0.3.0 run — same routes and counters, with `"version":"0.3.0"` in
`api-status.json` and `Server: RudyOS/0.3.0` in `http-headers.txt`.

Evidence lives in [`docs/evidence/`](docs/evidence/):

| Artifact | What it proves |
|---|---|
| `boot-serial.log` | kernel boot, VBE mode, E820 memory, NIC, desktop online |
| `desktop.png` | framebuffer desktop rendered by the kernel |
| `dashboard.html` | full dashboard served by the kernel HTTP stack |
| `http-headers.txt` | real HTTP/1.1 response headers from the kernel |
| `api-status.json` | live JSON telemetry endpoint |

> **Honest scope note (0.1.0).** This is a booting, self-hosting demonstration
> kernel — not a production server OS. 0.1.0 has no userland, no process
> scheduler, no persistent filesystem and no security model. Application
> compatibility for Linux, Windows and Android binaries does **not** exist for
> general programs; the single-task ring-3/static-ELF work delivered in 0.2.0 is
> described in section 3, and the full plan — including the honest effort
> estimates — is in
> [`docs/APP-COMPAT-ROADMAP.md`](docs/APP-COMPAT-ROADMAP.md).

---

## 2. 0.3.0 — a real Linux binary from disk (current release)

0.3.0 loads a **real prebuilt static Linux binary** — Alpine busybox 1.36.1,
1,025,960 bytes, SHA-256 `6d4ae568…` — from raw disk LBA 2048 with an ATA PIO
driver, registers it in ramfs as `/bin/busybox`, builds a SysV initial stack
(`argc`/`argv`/`auxv`) and runs it in ring 3. Its `uname -a` and `echo` applets
produce real output on the RudyOS console. A watchdog bounds user execution to
3 seconds, and a ring-3 fault now kills only the user task; the kernel shell,
the framebuffer desktop and the HTTP dashboard survive.

Disk layout (4 MiB image): boot sector, stage 2, kernel at LBA 64 (349,396
bytes = 683 sectors, padded to 349,696), busybox at LBA 2048 (2,004 sectors),
ext2 volume at LBA 4096 (2,048 sectors = 1 MiB), a writable RFS filesystem at
LBA 6144 (2,048 sectors = 1 MiB, exposed as /disk) and the boot-counter
sector at LBA 8191.

Verified serial output in QEMU:

```
[user] exec /apps/hello entry=0x400000
Hello from a static Linux ELF on RudyOS!
pid: 1                          <-- was 35 before the syscall-return fix
[user] exited code=0
demo        : /apps/hello exit=0
[user] exec /bin/busybox entry=0x401eb9
Linux rudyos 0.3.0 RudyOS 0.3.0 x86_64 Linux
[user] exited code=0
demo        : busybox uname exit=0
[user] exec /bin/busybox entry=0x401eb9
Hello from Alpine busybox on RudyOS!
[user] exited code=0
demo        : busybox echo exit=0
[user] exec /bin/busybox entry=0x401eb9
apps
bin
[user] exited code=0
demo        : busybox ls / exit=0
[user] exec /bin/busybox entry=0x401eb9
capp
hello
musl_printf
musl_ret
musl_unbuf
musl_write
[user] exited code=0
demo        : busybox ls /apps exit=0
...
xterm-style console ready
rudyos> httpd: served GET request
```

The full transcript is [`docs/evidence/boot-serial.log`](docs/evidence/boot-serial.log).

**Fixed (2026-12-06):** the musl stdio loop was caused by a single bug in the
syscall return path — `kernel/syscall_entry.S` reloaded the user data selector
into `%ax` *after* `popq %rax`, so every SYSCALL return value became `0x23`
(35). `getpid` printed 35, `write`/`writev` returned 35, and musl advanced its
stdio buffer by 35 bytes instead of the real count until the length went
negative. Removing the redundant post-pop segment reload fixed it: `pid: 1`,
`writev_ret r=0x1e`, and the real Alpine busybox `uname`/`echo` applets now exit
cleanly with status 0. See [EVIDENCE.md](docs/EVIDENCE.md) for the transcript.

## 3. 0.2.0 — ring 3 + static Linux ELF

The second milestone is deliberately small: prove the privilege boundary and a
Linux syscall ABI with static binaries, before any scheduler exists.

### 3.1 What it adds

* **Ring 3** — GDT user code/data selectors `0x18`/`0x20` (DPL 3), a 64-bit TSS
  at selector `0x28` whose `RSP0` points at a 16 KiB static syscall stack, and
  `enter_user()`/`user_return()` in `kernel/user.S` (an `iretq` down to CPL 3
  and a jump back into the kernel after `exit`).
* **Two syscall entry paths** — a DPL-3 `int 0x80` interrupt gate and the x86-64
  `syscall` instruction (`EFER.SCE`, `STAR`, `LSTAR` → `kernel/syscall_entry.S`,
  `FMASK` clearing `IF`/`DF`). Both build the same `Regs` frame and enter
  `syscall_dispatch()`; the Linux register ABI is `rax` = number,
  `rdi/rsi/rdx/r10/r8/r9` = arguments, result in `rax`. The return path uses
  `iretq` (not `sysret`), so the user selectors stay `0x1B`/`0x23`.
* **Static ELF64 loader** — validates an `ET_EXEC`/`EM_X86_64` image, copies its
  `PT_LOAD` segments to their virtual addresses, zero-fills `.bss`, marks the
  covering 2 MiB pages user-accessible and enters at `e_entry`. Only non-PIE
  static binaries linked at `USER_BASE = 0x400000` are accepted.
* **Read-only ramfs** — a static in-memory filesystem (16 files, 16 descriptors,
  512 KiB arena) holding the bundled demos at `/apps/hello` and `/apps/capp`, so
  `open`/`read`/`close` have real objects to work on.
* **Boot demo + shell commands** — `kmain()` auto-runs `/apps/hello` and
  `/apps/capp` in ring 3 before the shell starts, so a serial log proves user
  mode without keyboard input. `apps` lists the ramfs and `run PATH` re-runs a
  binary and prints its exit status.

On boot the serial log reports
`userland    : ring 3 + int 0x80 syscalls (/apps/hello, 4560 bytes)`.

### 3.2 Run the demo

```powershell
powershell -File os\tools\rebuild.ps1
powershell -File os\tools\boot.ps1 -Port 8090
```

Both demos run automatically at boot, before the shell prompt. Verified serial
output (excerpt) from the QEMU run:

```text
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
rudyos>
```

They can also be run by hand from the shell:

```text
rudyos> apps
ramfs: N file(s)
  /apps/hello          4560 bytes
  /apps/capp           4688 bytes
rudyos> run /apps/hello
exec: /apps/hello
[user] exec /apps/hello entry=0x...
...
[user] exited code=0
exit code: 0
```

`os/user/hello.S` is a hand-written assembly demo that only issues `write`,
`getpid` and `exit`; `os/user/capp.c` is the same contract written in C against
a mini libc header, compiled `-nostdlib -static -no-pie`. Both are real x86-64
Linux ELF executables built by `os/tools/build_user.sh` with GNU `as`/`ld`, and
that script also runs them natively under WSL as a validity check.

### 3.3 Syscalls that exist (and what they do)

| Number | Name | Behaviour in 0.2.0 |
|---|---|---|
| 0 | `read` | fd ≥ 3 reads from a ramfs file; fd 0 is not wired to the keyboard yet |
| 1 | `write` | fd 1/2 goes to the kernel console (and serial); fd ≥ 3 fails because the ramfs is read-only |
| 2 | `open` | opens an absolute ramfs path read-only; returns an fd |
| 3 | `close` | closes an fd |
| 39 | `getpid` | returns the pid of the single user task |
| 60 | `exit` | records the exit code and returns to the kernel shell |
| 9, 12 | `mmap`, `brk` | return `-ENOSYS` (not implemented) |

User pointers are bounds-checked against `[USER_BASE, USER_LIMIT)` before the
kernel copies to or from them. There is no `mmap`, no heap growth and no demand
paging.

### 3.4 Honest limitations

* **One user task, run to completion.** No scheduler and no
  `fork`/`execve`/`wait4`: a `run` finishes before the shell accepts the next
  command, and a user program that never exits hangs the console (no timeout,
  no kill).
* **No per-process address space.** Every user task shares the single identity
  map and the same page tables; the loader only flips the U/S bit on the pages
  of the binary it is about to run.
* **No `mmap`/`brk`, no dynamic linking, no libc.** Only `ET_EXEC` images
  without `PT_INTERP` are accepted; glibc binaries and `ld.so` do not run.
* **No user fault recovery.** A page fault or `#GP` raised in ring 3 reaches the
  ring-0 exception handler, which panics the kernel.
* **Read-only ramfs.** Files are placed in the arena at boot by the kernel;
  there is no create/write/unlink path and nothing persists across reboots.
* **Only the U/S bit as a security boundary.** No SMAP/SMEP, no ASLR, no stack
  canaries, no per-segment permissions (NX is not enabled by the bootloader).

Verified 0.2.0 numbers (2026-12-06, QEMU build log in
[EVIDENCE.md](docs/EVIDENCE.md)):

* kernel.bin: 47,812 bytes flat binary (94 sectors in the disk image, padded to
  48,128 bytes)
* bundled `/apps/hello` blob: 4,560 bytes; `/apps/capp` blob: 4,688 bytes
* evidence set: `os/docs/evidence/boot-serial.log`, `desktop.png`,
  `dashboard.html`, `http-headers.txt`, `api-status.json` — see
  [EVIDENCE.md](docs/EVIDENCE.md)

---

## 4. Build and run

Requirements:

* Windows with WSL2 (Ubuntu) + `gcc`, `binutils`, `as` (used as the cross toolchain)
* QEMU for Windows (x86_64) — placed in `build/qemu-win64/`
* The Rudy interpreter for the build tools — `cmake -B build-wsl-gcc . && cmake
  --build build-wsl-gcc -j --target rudy`; without it `build.sh` falls back to
  the POSIX shell twins of the two image tools (no Python needed either way)

```powershell
# from the repository root
powershell -File os\tools\rebuild.ps1        # kills a running QEMU, builds, checks image freshness
# then, in a second terminal, boot it (this call blocks while the VM runs):
powershell -File os\tools\boot.ps1 -Port 8090

# full end-to-end verification: rebuild, boot, check serial markers and the
# kernel HTTP server, capture evidence into os\docs\evidence\
powershell -File os\tools\e2e.ps1
```

Or directly inside WSL:

```bash
wsl -d Ubuntu bash /mnt/g/project/rudy-lang/os/tools/build.sh
```

### Docker and CI

`os/docker/Dockerfile` builds the same disk image from source in a build stage
and boots it with QEMU in the runtime stage — the container is a real RudyOS VM,
not a userspace app:

```bash
docker build -f os/docker/Dockerfile -t rudyos os
docker run --rm -p 8090:8090 rudyos
curl http://127.0.0.1:8090/api/status
```

The build stage downloads and checksum-verifies the pinned Alpine busybox via
`os/tools/fetch_busybox.sh`; `--build-arg FETCH_BUSYBOX=0` yields a kernel-only
image. Add `--device=/dev/kvm` to `docker run` for hardware acceleration —
without it QEMU falls back to TCG (same image, slower boot).

The runtime stage is Alpine (85 MB image; QEMU 9 ships its own SeaBIOS blobs).
The framebuffer desktop is headless by default; to watch the 1920×1080 UI over
VNC:

```bash
docker run --rm -p 8090:8090 -p 5900:5900 -e RUDYOS_DISPLAY=vnc rudyos
# then point any VNC viewer at 127.0.0.1:5900
```

Or use Compose for the same stack:

```bash
docker compose -f os/docker/docker-compose.yml up --build
```

The runtime image runs as an unprivileged user (uid 1001) and never writes the
disk image back, so it also works with a read-only root filesystem:

```bash
docker run --rm --read-only --tmpfs /tmp:rw,size=64m -p 8090:8090 rudyos
# hardware acceleration on Linux: add --device=/dev/kvm and the kvm group
docker run --rm --device=/dev/kvm --group-add "$(stat -c %g /dev/kvm)" \
       -p 8090:8090 rudyos
```

Tagging `os-v*` runs `.github/workflows/os-release.yml`: it rebuilds the image
with `SOURCE_DATE_EPOCH` pinned to the tag commit, verifies two builds match,
smoke-boots it, and attaches `rudyos-<tag>.img`, `.img.sha256` and
`.build-manifest.txt` to the release. Set the repository variable
`RUDYOS_PUBLISH_GHCR=true` to also push `ghcr.io/<repo>/rudyos:<tag>`.

Headless verification runs on Linux and in CI (`.github/workflows/os-boot.yml`),
and checks the same serial/HTTP contracts as `e2e.ps1`, including the HMP
screenshot evidence (`os/build/evidence/desktop.png`):

```bash
bash os/tools/e2e-linux.sh      # build + boot + serial/ring-3/HTTP checks
bash os/tools/e2e-docker.sh     # build the image + boot it + Docker HEALTHCHECK
```

Builds are reproducible: `build.sh` pins `SOURCE_DATE_EPOCH` to the commit time,
so the same source produces the same `kernel.bin` and `rudyos.img` bytes, and
every build writes `os/build/checksums.txt`. Verify it yourself with:

```bash
bash os/tools/verify-repro.sh   # builds twice and compares the hashes
```

The container image carries that manifest as `/rudyos.checksums.txt`, and
`e2e-docker.sh` re-hashes `/rudyos.img` inside the running container to prove the
booted bytes match what the build recorded. Reproducibility is per toolchain:
the image pins Debian bookworm GCC inside the build stage, so verify with that
same environment (the Docker build) when comparing hashes across machines.

The build is a plain GCC/ld/objcopy pipeline with a custom linker script — no
CMake, no external SDK:

```
os/boot/stage1.S        MBR: loads stage 2 via INT 13h LBA
os/boot/stage2.S        VBE 32bpp mode picker, BIOS font, E820, A20,
                        kernel load, 64-bit page tables, long-mode trampoline
os/kernel/entry.S       kernel entry: SSE2 enable, BSS zero, call kmain
os/kernel/*.c           kernel: console, GDT/IDT, PIC/PIT, keyboard, mouse,
                        framebuffer GUI, PCI, e1000, ARP/IP/ICMP/TCP, HTTP, shell
os/kernel/elf.c         0.2.0 static ELF64 loader, user page mapping, ring-3 entry
os/kernel/ramfs.c       0.2.0 read-only in-memory filesystem
os/kernel/syscall.c     0.2.0 syscall dispatch (int 0x80 + SYSCALL)
os/kernel/syscall_entry.S  0.2.0 SYSCALL entry/iretq return
os/kernel/user.S        0.2.0 enter_user / user_return (iretq to CPL 3)
os/user/hello.S         raw-syscall assembly demo, statically linked at 0x400000
os/user/capp.c          same contract in C (no libc)
os/tools/build.sh       two-pass build (kernel → stage2 → stage1 → image)
os/tools/build_user.sh  builds and natively sanity-checks the demo ELF64 binaries
os/tools/image.rdy      raw disk image assembler, written in Rudy
os/tools/emit_blob.rdy  binary → deterministic C array, written in Rudy
os/tools/image.sh       POSIX bootstrap twin of image.rdy (no interpreter needed)
os/tools/emit_blob.sh   POSIX bootstrap twin of emit_blob.rdy
os/tools/e2e.ps1        end-to-end build/boot/HTTP/evidence harness (Windows)
```

The build's two generated artifacts — the disk image and the C blobs for the
demo ELFs — are produced by Rudy programs. `build.sh` runs them with the Rudy
interpreter built from this repository (`build-wsl-gcc/rudy`, or `$RUDY`); on a
clean checkout without one it falls back to the POSIX shell twins, which emit
exactly the same bytes. Nothing in the pipeline needs Python.

Kernel constraints: flat binary linked at `0x10000`, maximum 448 KB
(stage 2 loads it below the EBDA). The 0.1.0 image is **32 KB**; the 0.2.0
`kernel.bin` is **47,812 bytes** (94 sectors in the disk image, padded to
48,128 bytes); the 0.3.0 `kernel.bin` is **321,692 bytes** (629 sectors,
padded to 322,048 = about 70% of the ceiling). The 0.3.0 size is
toolchain-specific: the documented WSL build (GCC 13.3.0) gives 321,692 bytes,
while the Docker build stage (Debian GCC 12.2.0) gives 321,484 bytes
(628 sectors) from the same source. As with the image hashes, compare sizes
within one toolchain.

---

## 5. Boot chain

```
BIOS (SeaBIOS)
  └─ LBA 0: stage 1 (512 B, 0x55AA MBR)
        └─ LBA 1..: stage 2 (real mode)
              ├─ VBE: query mode list, pick 32bpp linear framebuffer
              ├─ INT 10h AX=1130 BH=06: grab BIOS 8×16 font pointer
              ├─ INT 15h E820: memory map
              ├─ INT 13h LBA: load kernel to 0x10000 (64-sector chunks)
              ├─ page tables: PML4 + PDPT + 4 PDs, 2 MiB pages, 4 GiB identity
              └─ CR4.PAE / EFER.LME / CR0.PG → long mode → 0x10000
                    └─ kentry → kmain → desktop + HTTP server
```

The framebuffer address, pitch, size, font pointer, E820 map and boot drive are
passed in a small `BootInfo` structure at physical `0x7800`.

---

## 6. Layout

```
os/
├── README.md
├── boot/            stage1.S, stage2.S          (real-mode boot chain)
├── include/rudyos.h kernel API, BootInfo, user-mode constants and syscall numbers
├── include/ramfs.h  ramfs API contract
├── kernel/          entry.S, isr.S, user.S and the C kernel
│   ├── fb.c         framebuffer primitives
│   ├── gui.c        desktop, cards, console, cursor
│   ├── e1000.c      NIC driver (legacy TX/RX descriptor rings)
│   ├── net.c        ARP, IPv4, ICMP, TCP (single listener), HTTP dispatch
│   ├── http.c       dashboard HTML/CSS/JS and JSON API
│   ├── elf.c        static ELF64 loader and user-page mapping   (0.2.0)
│   ├── ramfs.c      read-only in-memory filesystem              (0.2.0)
│   ├── syscall.c    int 0x80 + SYSCALL dispatch                 (0.2.0)
│   ├── ata.c        ATA PIO loader for the disk app image       (0.3.0)
│   ├── sched.c      v0.4 task table + cooperative scheduler, boot self-test
│   ├── sched.S      v0.4 task_switch() (callee-saved registers)
│   └── ...          console, serial, gdt, idt, pic, timer, keyboard, mouse,
│                     pci, string, shell, io
├── user/            hello.S, capp.c, mini_libc.h, user.ld      (0.2.0 demos)
├── tools/           build.sh, build_user.sh, image.rdy, emit_blob.rdy,
│                    image.sh, emit_blob.sh, rebuild.ps1, boot.ps1,
│                    e2e.ps1, e2e-linux.sh, e2e-docker.sh, fetch_busybox.sh,
│                    screenshot.py, regionqa.py, pcapdump.py
├── docker/          Dockerfile (build stage), entrypoint.sh (QEMU boot stage),
│                    docker-compose.yml
└── docs/            ARCHITECTURE.md, APP-COMPAT-ROADMAP.md, EVIDENCE.md,
                     V0.4-PLAN.md, STORAGE.md, AUDIT-LOG.md, and per-topic notes;
                     evidence/
```

---

## 7. Design decisions

* **Ring 0 first, then one honest ring-3 step.** 0.1.0 optimised for "visible
  progress on real hardware" over isolation. 0.2.0 adds the privilege boundary,
  a syscall ABI, an ELF loader and a filesystem, but deliberately keeps a single
  user task and the shared identity map. A real scheduler and per-process
  address spaces come only after that boundary is proven.
* **Own bootloader instead of GRUB.** The boot path is part of the OS, is only
  ~1.6 KB of real-mode code, and removes every external build dependency.
* **BIOS + VBE first, UEFI later.** QEMU/SeaBIOS and most legacy servers boot
  this image directly. UEFI GOP support is roadmap work.
* **Same data, two front-ends.** The framebuffer dashboard and the browser
  dashboard read the same kernel counters; the HTTP server is a real TCP/IP
  implementation on top of a real NIC driver, not a host proxy.
* **No faked numbers.** All values in the GUI, dashboard and JSON come from
  kernel counters (PIT ticks, E820 scan, e1000 descriptors, HTTP hits).

---

## 8. Roadmap

This is the **canonical milestone sequence** for RudyOS. Other documents —
[`docs/APP-COMPAT-ROADMAP.md`](docs/APP-COMPAT-ROADMAP.md) in particular — use
the same numbers and defer to this table when they disagree.

| Version | Theme | Status |
|---|---|---|
| 0.1.0 | framebuffer desktop, e1000, ARP/IPv4/ICMP/TCP, kernel HTTP server | done, verified in QEMU |
| 0.2.0 | ring 3, `int 0x80` + `syscall`, static ELF64 loader, read-only ramfs | done, verified in QEMU |
| 0.3.0 | ATA PIO disk loading of a real static Linux binary (Alpine busybox), VFS-lite for `ls`, syscall return-path fix | done, verified in QEMU |
| v0.4 | **process model**: round-robin scheduler, one address space per task (own CR3), `fork`/`execve`/`wait4`, pipes + `dup2`; read-only ext2 volume | done, verified in QEMU |
| v0.5 | signals (S1), writable storage (RFS + ext2 in-place write + FAT12), `.rdy` runtime, hypervisor NPT/injection progress | **done, verified in QEMU** (`/proc` stubs in 0.5.1; sockets/futex move to 0.6) |
| v0.6 | hypervisor: H0 CPUID probe + AMD SVM VMRUN/VMMCALL + emulated UART (`0x3F8`) verified; NPT (H3) implemented but QEMU TCG exits NPF; Intel VMX, ACPI, more devices not built | **in progress** |
| v0.7 | Android VM image on the same hypervisor | **blocked on v0.6** — guest contract, image intake rules and acceptance gates in [`docs/V0.7-PLAN.md`](docs/V0.7-PLAN.md) |
| v0.8 | (optional) Wine port on the Linux ABI | optional |
| v1.0 | production shape: UEFI, SMP, network hardening, TLS termination, package/service model, image signing | planned |

### v0.4 — process model (done, verified in QEMU)

v0.4 replaces today's "one user task, run to completion" model with real
processes. The binding contract, task layout and milestone list live in
[`docs/V0.4-PLAN.md`](docs/V0.4-PLAN.md). When it is done, all of the following
will be true and proven by the end-to-end harness:

* round-robin scheduling driven by the PIT tick, with per-task 16 KiB kernel
  stacks and a ready queue;
* one address space per task — its own CR3 and its own physical frames for
  image, heap and stack (built on the frame allocator and page-space support);
* `fork`/`vfork`/`clone`-lite, `execve`, `wait4`, `exit_group`, `getpid`/
  `getppid`, including zombie reaping;
* kernel pipes plus `dup2`/`fcntl(F_DUPFD)` and blocking read/write, so
  `busybox sh -c 'echo pipe-ok | cat'` and
  `busybox sh -c 'uname -a && echo chain-ok'` exit 0 with the expected stdout
  in the serial log.

**Status (commits `98cffee`, `9aa4679`, `73cf379`, `bae3779`).** All five
milestones in [`docs/V0.4-PLAN.md`](docs/V0.4-PLAN.md) are green and the kernel
boots them: the paging pools and page spaces (M1), the cooperative scheduler with
16 KiB per-task kernel stacks (M2), a CR3 per process where every user program —
including busybox — runs (M3), `fork`/`vfork`/`clone` + `execve` + `wait4` (M4)
and kernel pipes + `dup2` (M5). The serial log shows

```
pipeline-ok                    (busybox sh -c 'echo hi | cat')
chain-ok                       (busybox sh -c 'uname -s && echo chain-ok')
```

and `os/tools/e2e.ps1` asserts both. The image also contains a 1 MiB ext2
volume at LBA 4096 that the kernel mounts and reads (`/hello.txt`,
`/docs/readme.txt`) — see [`docs/STORAGE.md`](docs/STORAGE.md). e2e asserts
37/37 checks at that point (v0.4 storage markers plus the v0.5 signal demos;
42/42 once the v0.6 probe and SVM guest markers were added). Known limits,
still real:
the scheduler does not preempt a CPU-bound user task, writable storage exists
only through the small RFS on `/disk` (ext2 is still read-only, there is no FAT
and no crash consistency), and `/bin/<applet>` names are kernel aliases of
`/bin/busybox` rather than files.

### v0.5 — ABI breadth (in progress; signals S1 done)

v0.5 widens the Linux ABI from "processes run" to "libc can start": signals,
sockets, futex and `/proc`. The working plan, milestone order and honest limits
are in [`docs/V0.5-PLAN.md`](docs/V0.5-PLAN.md). The first slice is verified:

* `rt_sigaction`/`rt_sigprocmask`/`rt_sigreturn`, `kill`/`tgkill` and
  SIGCHLD-on-child-exit are real (`os/kernel/signal.c`); a handler runs in ring 3
  through a Linux-compatible 440-byte `rt_sigframe` and the user-supplied
  `SA_RESTORER` is honoured.
* Serial proof: `busybox sh -c "trap 'echo trap-ok' TERM; kill -TERM $$; echo
  after-trap"` prints `trap-ok` then `after-trap` and exits 0, while a shell
  without a handler dies from the default SIGTERM disposition with status 143 and
  never reaches its next command. e2e asserts all of it.
* Still open in S1: `EINTR` on blocking syscalls, job-control stop/continue,
  `SA_ONSTACK` delivery, per-handler `sa_mask`.

Next: S2 `AF_UNIX` sockets, S3 futex, S4 `/proc` stubs.

Application compatibility is discussed in detail — including why Windows and
Android binaries cannot run on a fresh kernel without enormous compatibility
layers, and what each stage buys — in
[`docs/APP-COMPAT-ROADMAP.md`](docs/APP-COMPAT-ROADMAP.md).

---

## 9. License

Same as the surrounding repository (Apache-2.0). RudyOS lives under `os/` and
does not link any third-party runtime code.
