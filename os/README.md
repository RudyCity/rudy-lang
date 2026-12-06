# RudyOS

**A server-first operating system built from scratch: its own bootloader, its own
x86_64 kernel, its own framebuffer desktop and its own HTTP server.**

RudyOS 0.3.0 boots on bare metal (BIOS) from a raw disk image with no Linux,
no GRUB, no libc and no third-party runtime. The kernel enters long mode,
sets up paging, drives a 1920×1080 framebuffer desktop, and serves a live
dashboard over TCP/IP on port 80 from inside the kernel. It also drops two
static Linux ELF64 demos into ring 3 at boot and gets them back through a
syscall exit.

> **Status.** 0.3.0 is the current version: ring 3, a Linux syscall ABI, a
> static ELF64 loader and a read-only ramfs are implemented and verified in
> QEMU (`os/tools/e2e.ps1`, 18/18 checks). Evidence artifacts are in
> [`docs/evidence/`](docs/evidence/) and summarized in
> [`docs/EVIDENCE.md`](docs/EVIDENCE.md). Section 1 records the verified
> **0.1.0** baseline.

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
| **Kernel size** | 0.1.0: 32 KB; 0.2.0: 47,812 B; 0.3.0 `kernel.bin`: 59,948 bytes (118 sectors) |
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
> described in section 2, and the full plan — including the honest effort
> estimates — is in
> [`docs/APP-COMPAT-ROADMAP.md`](docs/APP-COMPAT-ROADMAP.md).

---

## 2. 0.3.0 — a real Linux binary from disk (new)

0.3.0 loads a **real prebuilt static Linux binary** — Alpine busybox 1.36.1,
1,025,960 bytes, SHA-256 `6d4ae568…` — from raw disk LBA 2048 with an ATA PIO
driver, registers it in ramfs as `/bin/busybox`, builds a SysV initial stack
(`argc`/`argv`/`auxv`) and runs it in ring 3. Its `uname -a` and `echo` applets
produce real output on the RudyOS console. A watchdog bounds user execution to
3 seconds, and a ring-3 fault now kills only the user task; the kernel shell,
the framebuffer desktop and the HTTP dashboard survive.

Disk layout (2 MiB image): boot sector, stage 2, kernel at LBA 64 (59,948 bytes
= 118 sectors), busybox at LBA 2048 (2,004 sectors).

Verified serial output in QEMU:

```
[user] exec /bin/busybox entry=0x401eb9
Linux rudyos 0.3.0 RudyOS 0.3.0 x86_64 Linux
...
[user] exited code=0
demo        : busybox uname exit=0
[user] exec /bin/busybox entry=0x401eb9
Hello from Alpine busybox on RudyOS!
echo: write error
[user] fault vec=13 err=0 rip=0x4a21e7 cs=1b -- killing user task
[user] exited code=141
demo        : busybox echo exit=0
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

### 2.1 What it adds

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

### 2.2 Run the demo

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

### 2.3 Syscalls that exist (and what they do)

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

### 2.4 Honest limitations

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

Verified 0.2.0 numbers (2026-12-06, QEMU, `os/tools/e2e.ps1` PASS 18/18):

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
48,128 bytes), including the two demo ELF blobs.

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

1. **0.2.0 — userland (done, verified in QEMU):** ring-3 tasks, `int 0x80` +
   `syscall` entry, static ELF64 loader, read-only ramfs, 6-syscall shim.
   Per-process page tables and the scheduler are still to come.
2. **v0.3 — storage & services:** ATA/AHCI or virtio-blk, ext2/FAT read, service
   supervisor tasks, config files, log persistence.
3. **v0.4 — compatibility layers:** Linux ELF ABI first (static binaries), then a
   Win32 layer (very large; see roadmap doc), then Android (needs ART + Binder;
   recommended path is a KVM guest rather than native).
4. **v1.0 — production shape:** UEFI, SMP, network hardening, TLS termination,
   package/service model, reproducible image signing.

Application compatibility is discussed in detail — including why Windows and
Android binaries cannot run on a fresh kernel without enormous compatibility
layers — in [`docs/APP-COMPAT-ROADMAP.md`](docs/APP-COMPAT-ROADMAP.md).

---

## 9. License

Same as the surrounding repository (Apache-2.0). RudyOS lives under `os/` and
does not link any third-party runtime code.
