# RudyOS Architecture (v0.1.0 baseline + 0.2.0 + v0.3.0)

This document describes what the kernel actually does — no aspirational claims.
Sections 1–5 cover the verified v0.1.0 baseline; sections 6–9 describe the 0.2.0
modules (ring 3, `int 0x80` + `syscall` entry, static ELF64 loader, ramfs);
sections 12–13 describe what v0.3.0 added (ATA PIO disk binaries, VFS-lite).
All of that is verified in QEMU. Section 14 is the v0.4 process model, which is
**in progress and not done** ([V0.4-PLAN.md](V0.4-PLAN.md)). For the
app-compatibility plan see [APP-COMPAT-ROADMAP.md](APP-COMPAT-ROADMAP.md);
milestone numbers follow [../README.md §8](../README.md#8-roadmap).

## 1. Boot chain

### 1.1 Stage 1 — MBR (`boot/stage1.S`, 512 bytes)

* Loaded by the BIOS at `0x7C00`, linked at `0x7C00`, ends with `0x55AA`.
* Saves the boot drive from `DL`, then reads `STAGE2_SECTORS` sectors from LBA 1
  into `0x0000:0x8000` using INT 13h AH=42h (LBA DAP) one sector at a time.
* Jumps to `0x0800:0x0000`. Any BIOS read error prints `RudyOS: disk read error`.

### 1.2 Stage 2 — real mode (`boot/stage2.S`, ~1.1 KB)

Responsibilities, in order:

1. **Grab the BIOS 8×16 font** with INT 10h `AX=1130 BH=06`, store the physical
   pointer (`ES:BP` → `ES*16+BP`) for the kernel. The kernel never embeds a font.
2. **Select a VBE mode.** INT 10h `AX=4F00` fills the controller info at
   `0x0800`; the mode list far pointer lives at `0x080E/0x0810`. For every mode:
   INT 10h `AX=4F01` into `0x0A00`, require attributes bit0 (supported),
   bit4 (graphics), bit7 (linear framebuffer), 32 bpp, direct-color model,
   width ≤ 1920, height ≤ 1080, then keep the largest area. The winning mode is
   set with `AX=4F02 BX=mode|0x4000`. QEMU stdvga yields 1920×1080×32.
3. **E820 map** with INT 15h `E820` into `0x7000`, count at `0x77F0`
   (max 80 entries).
4. **A20** via port `0x92`.
5. **Load the kernel** from LBA 64 in 64-sector chunks into `0x10000`, each
   chunk landing at `0x1000 + i*0x800` paragraphs. Kernel size is baked in at
   assembly time from the previous build step.
6. **Page tables** at `0x1000..0x6FFF`: PML4[0] → PDPT, four PDs, 512 × 2 MiB
   entries each (identity map of the first 4 GiB, present+rw+PS). Entries are
   **8 bytes** in long mode.
7. **Long mode**: `CR4.PAE`, `CR3`, `EFER.LME`, `CR0.PG`, far jump to the 64-bit
   descriptor, stack at `0x90000`, then `jmp 0x10000` with `RDI = 0x7800`.

### 1.3 Kernel entry (`kernel/entry.S`)

Clears `CR0.EM`, sets `CR0.MP`, sets `CR4.OSFXSR|OSXMMEXCPT`, runs `fninit`,
zeros `.bss`, then calls `kmain(BootInfo *)`. SSE2 must be enabled before any
compiler-generated code runs; without it GCC's `movdqa`-style output raises #UD.

### 1.4 BootInfo (`include/rudyos.h`)

`magic 'RUDO'`, framebuffer address/pitch/width/height/bpp, BIOS font address and
rows, E820 buffer/count, boot drive, kernel sector count. Written by stage 2 at
physical `0x7800`.

## 2. Kernel core

| Component | File | Notes |
|---|---|---|
| Serial console | `serial.c` | COM1 115200 8N1, polled TX |
| Framebuffer console | `console.c` | text grid over the framebuffer, scrolls, mirrors `kprintf` to serial |
| Formatting | `string.c` | freestanding `memset/memcpy/str*`, `ksnprintf` (`%s %c %d %u %x %p`) |
| GDT | `gdt.c` | null, 64-bit kernel code `0x08`, kernel data `0x10`, user code `0x18` (DPL 3), user data `0x20` (DPL 3), TSS descriptor `0x28`/`0x30`; reload via far return |
| IDT + ISRs | `idt.c`, `isr.S` | 48 vectors: 32 exceptions (error-code variants handled), 16 IRQs; 64-bit interrupt gates on selector `0x08`; DPL-3 `int 0x80` syscall gate (0.2.0) |
| Syscalls | `syscall.c`, `syscall_entry.S` | 0.2.0: `int 0x80` + `SYSCALL` (`EFER.SCE`/`LSTAR`) entry, Linux syscall numbers, user-pointer checks |
| ELF64 loader | `elf.c` | 0.2.0: static `ET_EXEC` parser/loader, user-page U/S marking, iretq entry |
| ramfs | `ramfs.c` | 0.2.0: static read-only in-memory filesystem |
| PIC | `pic.c` | 8259 remap to `0x20/0x28`, mask all, unmask IRQ0/1/2/12 |
| PIT | `timer.c` | channel 0, mode 3, 100 Hz; `timer_ms()` |
| Keyboard | `keyboard.c` | scan set 1, shift/ctrl/caps, 256-byte ring buffer |
| Mouse | `mouse.c` | PS/2 aux port, IRQ12, 3-byte packets, clamped cursor position |

Exception policy: an unhandled CPU exception prints vector/error/RIP on serial and
halts (no recovery attempts, no fake progress).

## 3. Framebuffer desktop

`fb.c` provides pixels, fills, rectangles, lines, vertical gradients, 8×16 BIOS
glyphs and a 2× scaled text mode. `gui.c` composes a fixed layout:

* header: brand, version, uptime, “kernel online” pill;
* system card: uptime, architecture, display, timer, interrupt state;
* memory card with E820 bar, network card with MAC/IP/packet/HTTP counters;
* services card (`kernel`, `framebuffer desktop`, `e1000 network`, `httpd :80`);
* console card fed by `kprintf` through a 160-line ring buffer, with an input
  line; Enter executes the same shell commands as the serial console;
* PS/2 mouse cursor drawn as a 16×16 arrow.

Redraw strategy is deliberately simple: static wallpaper once, dynamic panel
content on a 250 ms timer using PIT ticks. `console_putc` becomes a no-op once
the GUI is active so log text does not scribble over the desktop.

## 4. Network stack

### 4.1 e1000 driver (`e1000.c`)

* PCI scan finds `8086:100E` (`pci.c` walks bus/dev/func, skipping empty slots;
  enables MEM + BUS MASTER and reads BAR0).
* Legacy descriptor rings: 32 RX + 32 TX descriptors (16 bytes each) with
  2 KiB static buffers, all 16-byte aligned and identity-mapped.
* Init: `CTRL.RST` → wait → `CTRL.SLU|ASDE`, clear MTA, read MAC from RAL/RAH,
  set `RDBAL/RDLEN/RDH/RDT` and `RCTL` (EN, SBP, UPE, BAM, SECRC, LPE), set
  `TDBAL/TDLEN/TDH/TDT` and `TCTL`.
* `e1000_send` writes a descriptor with `EOP|IFCS|RS`, rings the tail, spins on
  the DD status bit. `e1000_receive` polls the DD bit, copies the frame, clears
  status and returns the descriptor to the ring.

### 4.2 IP stack (`net.c`)

Implemented from scratch, single connection at a time:

* **Ethernet**: type dispatch (ARP, IPv4).
* **ARP**: replies to requests for `10.0.2.15`, gratuitous ARP for the gateway.
* **IPv4**: validates IHL/version; **uses the IP total-length field** rather than
  the padded Ethernet frame length (a 60-byte minimum frame otherwise looks like
  a 6-byte payload and corrupts TCP streams — this bug was found and fixed with
  packet-capture evidence).
* **ICMP**: echo request → echo reply with a recomputed checksum.
* **TCP**: passive open on port 80, SYN/SYN-ACK handshake, sequence/ack
  tracking, payload reassembly into a 2 KiB request buffer, response split into
  ≤1100-byte segments, FIN after the response. Checksums include the IPv4
  pseudo-header.
* **Static configuration**: `10.0.2.15/24`, gateway `10.0.2.2` (QEMU user-mode
  networking). No DHCP, no retransmission timer, no congestion control, no
  out-of-order handling — acceptable for the local dashboard, not for the internet.

### 4.3 HTTP (`http.c`)

* `GET /` → dashboard: dark single-page UI, system/memory/network/services cards,
  and a small script that polls `/api/status` every 2 s.
* `GET /api/status` → JSON counters (uptime, rx/tx, http hits, memory, IP).
* `GET /favicon.ico` → 204; other methods → 405; unknown routes fall back to the
  dashboard.
* Response headers are exactly what the kernel emits: `HTTP/1.1 200 OK`,
  `Content-Type`, `Content-Length`, `Connection: close`, `Server: RudyOS/0.2.0`,
  `Cache-Control: no-store`.

## 5. Memory model

* Identity-mapped first 4 GiB via 2 MiB pages; no higher-half mapping, no
  physical allocator, no `malloc`.
* All kernel state is static (`.bss`), zeroed at entry. Buffers: two 2 KiB
  network frames, 32×2 KiB RX and TX pools, 8 KiB TCP response, 7 KiB HTML body,
  160-line GUI log, page tables in low memory.
* E820 is scanned at boot for reporting only; memory allocation is roadmap work.
* 0.2.0 keeps the identity map: user pages are the same physical 2 MiB pages with
  the U/S bit set, so user virtual addresses equal physical addresses. The user
  window is `[0x400000, 0x8000000)` and the user stack is mapped at
  `0x7FEC0000..0x7FF00000`; see section 7.

## 6. Ring 3 and syscalls (0.2.0)

### 6.1 Selectors, TSS and the ring-3 transition

The GDT (`kernel/gdt.c`) has seven entries:

| Selector | Descriptor |
|---|---|
| `0x08` | 64-bit kernel code, DPL 0 |
| `0x10` | kernel data, DPL 0 |
| `0x18` | 64-bit user code, DPL 3 (`0x1B` with RPL 3) |
| `0x20` | user data, DPL 3 (`0x23` with RPL 3) |
| `0x28`/`0x30` | 64-bit TSS (16-byte descriptor) |

`tss_init()` builds the 104-byte TSS in `.bss`, sets `RSP0` to the top of a
16 KiB static kernel stack, fills the two halves of the TSS descriptor at
`0x28`/`0x30`, reloads the GDT and executes `ltr $0x28`. The same stack top is
exported as `g_kernel_rsp0` for the `syscall` path. `RSP0` is what the CPU uses
to switch stacks when an interrupt or trap arrives from CPL 3; the IST slots are
unused and there is no I/O bitmap (`IOPL` is 0 for user code).

`enter_user(entry, stack)` in `kernel/user.S` loads DS/ES/FS/GS with `0x23`,
pushes the iretq frame `SS 0x23, RSP user_stack, RFLAGS 0x202, CS 0x1B, RIP entry`
and executes `iretq`. `user_return(kernel_rsp, kernel_rip, code)` restores the
kernel data segments, loads `rsp`/`rax`, sets `IF` and jumps back to the
`resume:` label in `elf_exec()`.

### 6.2 Two entry paths: `int 0x80` and `syscall`

* **`int 0x80`** — `syscall_init()` installs vector `0x80` through
  `idt_set_gate(0x80, isr128, 3)`, which produces gate flags `0xEE` (present,
  DPL 3, 64-bit interrupt gate). Because it is an interrupt gate, `IF` is cleared
  on entry. `isr128` uses the common stub: it pushes a dummy error code and the
  vector, saves all 15 general-purpose registers, calls `isr_handler()`, and
  `iretq`s back. `isr_handler()` routes vector `0x80` to `syscall_dispatch()`.
* **`syscall`** — the same `syscall_init()` also enables `EFER.SCE`, programs
  `STAR` with kernel CS `0x08`/SS `0x10`, points `LSTAR` at
  `kernel/syscall_entry.S`, and sets `FMASK = 0x600` so `IF` and `DF` are clear
  during entry. `SYSCALL` does not switch stacks, so the entry code saves the
  user `RSP` in `g_user_entry_rsp`, loads `g_kernel_rsp0`, and builds the same
  `struct Regs` frame (using `R11` for RFLAGS and `RCX` for the return RIP)
  before calling `syscall_dispatch()`. Both paths return with `iretq`; `SYSRET`
  is deliberately not used because its selector arithmetic does not match the
  `0x1B`/`0x23` GDT layout.

### 6.3 Syscall ABI and dispatch

Arguments follow the Linux x86-64 convention: `rax` = syscall number,
`rdi`, `rsi`, `rdx`, `r10`, `r8`, `r9` = arguments, result in `rax`; negative
return values are `-errno` (`-14` = `EFAULT`, `-9` = `EBADF`, `-38` = `ENOSYS`).

| Number | Syscall | 0.2.0 implementation |
|---|---|---|
| 0 | `read` | fd 0 returns 0 (keyboard not wired); fd ≥ 3 reads from ramfs |
| 1 | `write` | fd 1/2 goes to `kprintf`; fd ≥ 3 fails (read-only ramfs) |
| 2 | `open` | `ramfs_open()` on an absolute path, read-only |
| 3 | `close` | `ramfs_close()` |
| 9 | `mmap` | `-ENOSYS` |
| 12 | `brk` | `-ENOSYS` |
| 39 | `getpid` | returns the pid of the single user task |
| 60 | `exit` | records `g_user_exit_code`, then `user_return()` back into `elf_exec()` |

`syscall_dispatch()` copies `r->rdi/rsi/rdx` into the first three arguments and
switches on `r->rax`; the 4th–6th Linux argument registers are not consumed yet
because no current syscall needs them.

### 6.4 User-pointer handling

`user_range_ok(addr, len)` requires `addr >= USER_BASE`, rejects wrap-around,
and requires `addr + len <= USER_LIMIT`. `copy_from_user()` applies that check
before every kernel read of a user buffer; `sys_write` clamps a single write to
512 bytes and terminates it, and `sys_open` copies the path one byte at a time
under the same check. There is no SMAP/SMEP and user and kernel share one set of
page tables, so the U/S bit is a *functional* boundary (ring 3 cannot touch
supervisor pages), not a hardened security boundary.

## 7. ELF64 loader (0.2.0)

`kernel/elf.c` has a pure parser (`elf_image_from_blob`), the loader
(`elf_exec`/`elf_load_image`) and the kernel↔user handoff.

### 7.1 Validation

`elf_image_from_blob()` rejects anything that is not:

* ELF64, little-endian, `EV_CURRENT`, with well-formed `e_ident`;
* `ET_EXEC` (no PIE), `EM_X86_64`, `e_version` current;
* `e_ehsize = 64`, `e_phentsize = 56`, and `1 <= e_phnum <= 8`;
* a program-header table that lies fully inside the blob;
* an entry point inside `[USER_BASE, USER_LIMIT)`;
* every `PT_LOAD` with `filesz <= memsz`, `vaddr` inside the user window,
  segment end inside the window, and file offsets inside the blob;
* at least one `PT_LOAD`, with the entry point backed by one of them.

Non-`PT_LOAD` headers are ignored (there is no dynamic linker, so binaries that
need an interpreter do not work anyway). The parser touches only the supplied
blob and output buffer, so `os/tests/elf_test.c` can exercise it on the host.

### 7.2 Loading and page marking

`USER_BASE = 0x400000`, `USER_LIMIT = 0x8000000`, `USER_STACK_TOP = 0x7FF00000`,
`USER_STACK_SIZE = 0x40000` (256 KiB). The kernel keeps the 4 GiB identity map
built by stage 2 (`PML4[0] → PDPT[0..3] → PD0..PD3`, 2 MiB pages at physical
`0x3000..0x6FFF`), so user virtual addresses equal physical addresses.
`user_map(addr, size, 1)` walks the 2 MiB page-table entries covering a segment,
sets the U/S bit (and skips pages below `USER_BASE`), then reloads CR3 to flush
the TLB. The loader then copies `filesz` bytes from the blob and zero-fills the
`.bss` tail (`memsz - filesz`). All user pages are writable and executable:
there is no `EFER.NXE`, no per-segment permissions and no demand paging.

### 7.3 Initial stack

The stack region `0x7FEC0000..0x7FF00000` is marked user-accessible and
`build_user_stack()` writes a minimal SysV frame at the top: `argc = 0`,
`argv[0] = NULL`, `envp[0] = NULL`, an `AT_NULL` auxv pair, plus one pad word so
`RSP` is 16-byte aligned at `_start`. There are no argument strings.

### 7.4 Enter/return handoff

`elf_exec()` looks the path up in ramfs, validates and loads it, prints
`[user] exec %s entry=%p`, then records `g_user_kernel_rsp` (the kernel `RSP`
inside `elf_exec`) and `g_user_kernel_rip` (address of the `resume:` label)
before calling `enter_user()`. When the program issues `exit(60)`,
`syscall_dispatch()` stores the code in `g_user_exit_code` and calls
`user_return()`, which restores the saved kernel stack/segments and jumps to
`resume:`. That label reads only globals (the old stack frame is gone), prints
`[user] exited code=%d` and returns the code to the shell, which prints
`exit code: %d`. Any other way out of ring 3 (a fault, an unknown syscall that
returns to bad code, a hang) does not recover.

### 7.5 What is deliberately rejected

A default `ld -Ttext=0x400000` layout also emits the ELF headers as a `PT_LOAD`
at `0x3ff000`; the loader rejects any segment below `USER_BASE`. The demo
binaries therefore link through `os/user/user.ld`, which produces a single
read+execute `PT_LOAD` at exactly `0x400000` with `_start` as its first byte.

## 8. ramfs (0.2.0)

`kernel/ramfs.c` is a static, read-only in-memory filesystem:

* 16 file slots, 16 descriptors, a 512 KiB static arena in `.bss`;
* flat absolute path strings, each shorter than 64 bytes, duplicated by
  `ramfs_add()` into the arena (duplicate paths and a full table are rejected);
* `ramfs_lookup()` returns a direct pointer and length; `ramfs_open()` returns
  the lowest free descriptor; `ramfs_read()` advances a per-descriptor cursor
  and returns 0 at EOF; `ramfs_close()` frees the descriptor;
* `ramfs_write()` always fails — there is no create, write or unlink path, and
  content never persists across reboots;
* the shell's `apps` command enumerates the table.

At boot `kmain()` copies the bundled ELF blobs into the arena (`/apps/hello`,
`/apps/capp`) before running them; nothing else creates files.

## 9. Why no scheduler yet

This section explains the 0.2.0 state. v0.4 M2 (commit `9aa4679`) has since
added a cooperative scheduler over kernel tasks with per-task kernel stacks —
see section 14 — but user processes are still one-at-a-time.

0.2.0 deliberately has no scheduler:

* The PIT fires at 100 Hz and `timer_irq()` only counts ticks; interrupts are
  serviced (including while ring 3 runs, because user `RFLAGS` has `IF` set) but
  they always return to the same context.
* There is no task structure, no ready queue, no per-task kernel stack (TSS
  `RSP0` points at one global stack) and no address-space switch. `elf_exec()`
  runs one user image synchronously and gets control back only through `exit`.
* While the user image runs, the shell loop (which is what polls the NIC and
  redraws the GUI) is not running, so HTTP and the desktop are effectively
  paused for the duration of a demo that does not exit quickly.
* `fork`/`execve`/`wait4` need all of the missing pieces above (plus a way to
  end a task on a fault), so they wait for the next milestone.

The order is intentional: getting the privilege boundary, syscall ABI and loader
right for one task is debuggable; a scheduler without per-process address spaces
would create the illusion of isolation without the substance.

## 10. Known limitations (v0.1.0)

The 0.2.0 `kernel.bin` was 47,812 bytes flat binary (94 sectors in the disk
image, padded to 48,128 bytes); the v0.3.0 `kernel.bin` is 321,692 bytes
(629 sectors, padded to 322,048) with the documented WSL build (GCC 13.3.0;
the Docker build stage's Debian GCC 12.2 produces 321,484 bytes / 628 sectors
from the same source). The 0.2.0 limitations are listed in sections 6–9; the
v0.3.0 limits are in sections 12–13.

* Ring 0 only in 0.1.0: a kernel bug is a machine bug. 0.2.0 adds a ring-3
  boundary but still runs one user task with no per-process address space, so
  there is no process isolation yet.
* Cooperative main loop: no scheduler, no preemption beyond interrupts (v0.4
  M2 adds a cooperative kernel-task scheduler — section 14).
* One TCP connection at a time; no retransmit/timeout handling.
* No persistent filesystem, no process model, no users, no TLS, no DHCP, no IPv6.
  0.2.0 adds a read-only ramfs and one static ELF process, but nothing that
  persists or schedules.
* BIOS/VBE only; no UEFI GOP, no SMP, no ACPI power management (shutdown uses
  the QEMU ACPI PM port).
* Mouse cursor repaint can leave a faint trail when it moves over the wallpaper.
* 448 KB kernel size ceiling from the real-mode load window.

## 11. Why these choices

The first milestone had to be *provable*: a machine that boots, draws, and answers
HTTP on its own stack, with artifacts anyone can reproduce. Everything that
requires isolation (userland, filesystems, foreign binaries) is deliberately left
for 0.2.0+, because half-implemented isolation is worse than none.


## 12. v0.3 — disk-loaded real Linux binaries

* **ATA PIO** (`kernel/ata.c`): primary master, 28-bit LBA, READ SECTORS (0x20),
  polling BSY/DRQ, 512-byte sector copy. The app image lives at LBA 2048 and is
  read into `0x0C000000` (identity-mapped RAM; moved there from `0x01000000`,
  which collided with the user `mmap` window).
* **External ramfs files**: `ramfs_add_external(path, ptr, len)` registers the
  loaded image without copying it into the 512 KiB arena; read/open/stat work
  exactly like copied files.
* **ELF loader**: accepts up to 32 program headers, loads only `PT_LOAD`,
  maps 2 MiB user pages, zeroes `.bss`, and builds `argc/argv/envp/auxv`. The
  busybox image maps 4 LOAD segments ending at `0x4fc1d8`.
* **Syscall surface** (v0.3 additions): `arch_prctl` FS, `brk`, `mmap`,
  `mprotect`, `munmap`, `set_tid_address`, `set_robust_list`, `rt_sigaction`,
  `rt_sigprocmask`, `sigaltstack`, `getrandom`, `uname`, `clock_gettime`,
  `gettimeofday`, `writev`, `readv`, `ioctl`, `fstat`, `newfstatat`, `lseek`,
  `openat`, `getcwd`, `prlimit64`, `setuid/setgid`, `exit_group`, plus ramfs
  fd renumbering (user fd = ramfs fd + 3) so 0/1/2 stay stdin/stdout/stderr.
* **Watchdog**: each user launch is bounded to 3 s of PIT wall clock; expiry
  returns to the kernel with exit code 124. Without a scheduler this is the only
  defence against a runaway ring-3 program.
* **Fault containment**: `isr_handler` checks `CS & 3`; a fault from ring 3 is
  reported and the task is terminated with `128 + vector` instead of panicking.
  Kernel shell, GUI and HTTP server continue.
* **Fixed ABI bug (v0.3)**: `syscall_entry.S` used to reload the user data
  selector into `%ax` after `popq %rax`, so every SYSCALL return value was
  clobbered with 0x23 (35). That corrupted `getpid`, `write` and `writev`
  returns and made musl's stdio loop compute negative lengths. The post-pop
  segment reload was removed (DS/ES are already the user selectors before the
  pops); Alpine busybox `uname`/`echo` now exit cleanly (status 0).
* **Disk layout** (2 MiB image, measured from the 0.3.0 build): stage 1 at LBA 0
  (512 B), stage 2 at LBA 1 (1,112 B), kernel at LBA 64 (321,692 bytes = 629
  sectors, padded to 322,048), app image at LBA 2048 (1,025,960-byte busybox
  payload in 2,004 sectors; ramfs registers it with the sector-padded length
  1,026,048).


## 13. v0.3 VFS-lite (for `busybox ls`)

The ramfs is a flat file table with no directory objects. To run real `ls`,
the syscall layer synthesises a small tree from that table:

* `/` lists `apps` and `bin`; `/apps` and `/bin` list the files whose ramfs
  path starts with that prefix.
* `getdents64(217)` fills standard `linux_dirent64` records
  (`d_ino`, `d_off`, `d_reclen`, `d_type`, `d_name`); the record length is
  `(19 + namelen + 7) & ~7` — the initial `16 + namelen` version was wrong by
  the 3 header bytes and truncated the following name.
* Legacy `stat(4)`/`lstat(6)` and relative `newfstatat` are resolved against the
  synthetic tree and the file table; a single directory descriptor carries the
  read cursor (`DIR_FD`), enough for `ls`.
* `fcntl` returns 0, `lseek` on the dir fd returns the requested offset.

## 14. v0.4 — process model (in progress, NOT done)

v0.4 replaces the single “run one user task to completion” path with real
processes. The binding contract (task layout, paging contract, milestones M1–M6)
is [V0.4-PLAN.md](V0.4-PLAN.md). The 0.3.0 tree (commit `7fbeae4`) has none of
it, and at the time of writing only M2 has landed (commit `9aa4679`: static task
table, 16 KiB per-task kernel stacks, `task_switch()`, boot self-test). Still
missing: user processes under the scheduler, per-task CR3, `fork`/`execve`/
`wait4` and pipes. When the rest lands it will add:

* PIT-tick round-robin and timer-IRQ context switches on top of the already
  landed primitives (static `Task` slots, 16 KiB per-task kernel stacks,
  `task_switch()`);
* one address space per task (own CR3, own 2 MiB frames) backed by the frame
  allocator/page-space code, plus a read-only ext2 driver for the filesystem
  side;
* `fork`/`vfork`/`clone`-lite, `execve`, `wait4`, `exit_group` and
  `getpid`/`getppid`;
* kernel pipes with `dup2`/`fcntl(F_DUPFD)` and blocking read/write, so
  `busybox sh -c 'echo pipe-ok | cat'` works.

Until this section says “done”, treat every v0.4 statement in the docs as a
plan. The current watchdog (3 s per user launch, exit code 124) remains the only
defence against a runaway ring-3 program.
