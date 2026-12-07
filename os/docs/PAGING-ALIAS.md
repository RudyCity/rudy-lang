# Paging alias window — design note (work in progress)

Status: **designed, attempted, not completed.** The experiment was reverted
before commit to keep the tree buildable; this note records the design, what was
tried, why it failed, and the exact next steps so the work is not lost.

## The problem

RudyOS keeps the kernel in the boot identity map: physical address `P` is also
kernel virtual address `P`. The physical frame allocator hands out frames from
`[16 MiB, usable_top)` (`os/kernel/paging.c`), so the kernel touches a frame by
dereferencing its numeric address.

Per-process address spaces copy the kernel's supervisor mappings, then override
some low-1-GiB 2 MiB entries with the process's own frames. As long as user
virtual windows stay outside the frame-pool address range this works, and the
v0.4 layouts were chosen that way (image 4 MiB, heap 6..16 MiB, stack and mmap
above 512 MiB).

Large binaries break that assumption. The static Rudy interpreter has a 20.7 MB
BSS (`memsz 0x13b0108`), so its image spans `0x400000..0x1B66000` and needs a
heap after it — i.e. user virtual addresses *inside* the frame-pool range. Once
that happens, the kernel's access to a frame at numeric address `P` is shadowed
by the process mapping at virtual address `P`; frame writes land in the wrong
place and task structures get corrupted (`[fork] no task slot`, busybox replies
`can't fork: Out of memory`).

## The design: a supervisor alias for physical RAM

Map physical RAM a second time at a kernel-only virtual base, and make the
kernel use that window whenever it touches a physical address:

```
PAGING_ALIAS_BASE = 0x80000000        (2 GiB; above USER_LIMIT, below MMIO)
alias(phys)      = 0x80000000 + phys  (for phys < 256 MiB)
new API:  void *paging_map_phys(u64 phys)
```

Why 2 GiB: all user virtual windows are below `USER_LIMIT` (2 GiB), and the
framebuffer/e1000 MMIO BARs live in the 3.75..4 GiB range, so both stay
untouched by the alias.

Implementation outline (about 40 lines plus call-site changes):

1. `paging_init()` patches the live PDPT entry 2 (`vaddr 2..3 GiB`) with its own
   PD whose entries 0..127 map physical 0..256 MiB supervisor-only 2 MiB pages.
   Allocate the PD from the 4 KiB pool when the boot tables do not have one.
2. `paging_phys_ptr()` / `paging_zero_frame()` in `paging.c` go through the
   alias (page tables themselves are at 12..16 MiB and can therefore never be
   shadowed).
3. Everything that turns a physical frame address into a pointer uses
   `paging_map_phys()`: `elf.c` (segment copy, stack zeroing, stack writes),
   `proc.c` (fork page copy, heap page zeroing).
4. `paging_space_create()` already copies the four kernel PDs, so every new
   process inherits the alias automatically.

## What the first attempt got wrong

Recorded so the next attempt does not repeat it:

* **Wrong PD index.** The alias was first placed at `0xF0000000` and patched
  entries 0..127 of the PD for `vaddr 3..4 GiB`. The correct index inside that
  PD is 384 (`0xF0000000` is 3.75 GiB), and putting the alias anywhere in
  `0xF0000000..0xFFFFFFFF` additionally clobbers the identity mapping of the
  framebuffer and e1000 MMIO BARs. Both mistakes caused reboots during GUI or
  device init.
* **Alias installed before the pools exist.** `paging_alias_init()` was called at
  the top of `paging_init()`, before `g_4k_*` is initialised, so a missing PD
  could not be allocated. The call must come after both pools are set up.
* **Missing PDPT[2] on this boot chain.** The alias check silently returned when
  PDPT[2] was absent (the stage-2 tables do not necessarily map the 2..3 GiB
  window), so `paging_map_phys()` then returned pointers into an unmapped
  window and the kernel faulted on the first frame touch. Convert or allocate
  the PD instead of returning.
* **SVM/VMM interaction.** With the alias present, `vmm_selftest()` (v0.6 SVM
  H2 probe) did not complete and the machine rebooted; with it disabled the boot
  reached the shell. Before landing the alias, check how `vmm.c` maps its VMCB
  and whether it assumes identity addresses for control structures.

## Test plan before claiming it works

1. Boot with the alias and no user processes: `e2e.ps1` must stay at PASS.
2. Boot with the alias plus the current v0.4/v0.5 demos: all existing markers
   (busybox shell pipeline, RFS, signals) still green.
3. Only then re-integrate the static Rudy app slot (`--app2`, LBA 8192) and a
   `.rdy` script; expected serial: `2`, `hello from static rudy`,
   `demo : rudy static script exit=0`.
4. Add e2e checks for the static-Rudy stdout.

Until step 4 passes, the honest claim stays: *the static Rudy interpreter builds
and starts on RudyOS but has not completed a script there* (see
`RUDY-ON-RUDYOS.md`).


## Round-8 attempt (2026-12-07): root cause confirmed, alias still not landed

The failure of the static Rudy runtime was reproduced with direct evidence. The
interpreter's image spans `0x400000..0x1C00000`, which **covers the physical
page-table pool addresses (12..16 MiB) and the low part of the frame pool**. The
kernel was reading page tables through the identity map, so it read the
interpreter's zero-filled BSS instead of the tables:

```
[user] exec /bin/rudy entry=0x4024a9 (pid 23 cr3=c00000)
[brkdiag] pid 23 req=0 t->cr3=c00000 act=c00000 pml4(t)=0 pml4(act)=0
```

So `t->cr3 == actual CR3`, and the PML4 frame is real (the image executes), but
`paging_phys_ptr()` dereferences the identity virtual address `0x00C00000`, which
the process maps to its own data. Every `brk`/`mmap` then fails and Rudy exits
with "Out of memory in Rudy runtime!". This confirms the design in this note:
kernel frame/page-table access must go through the alias window.

A second alias implementation attempt was made and reverted. It failed in a new,
instructive way:

1. `PDPT[2]` (vaddr 2..3 GiB, where `0x80000000` lives) is **absent** in this
   boot chain — not a 1 GiB leaf, just missing. The alias code allocated a PD
   frame and installed it. `paging_space_create()` then failed for every exec
   (`[pgc] pml4[0]=0`, "no page space").
2. The likely chain: `kernel_pml4` is a **cached identity pointer** captured in
   `paging_init()` before the alias exists; once the alias is installed and
   `paging_phys_ptr()` switches to alias addresses, that cached identity pointer
   is no longer the live table (or is read through a mapping that changed), so
   page-space creation sees an empty top-level entry.
3. `paging_alloc_frame4k()` zeroes frames through `paging_zero_frame()`, which
   itself will use the alias after the change. Calling it *before* the alias is
   installed (to allocate the alias PD) is a chicken-and-egg problem.

### Checklist for the next attempt

1. Install the alias PD **without** allocating a frame through the new
   alias-using allocator: reuse a statically reserved 4 KiB page, or zero the PD
   through identity bytes explicitly.
2. Do not cache identity pointers across `paging_init()`: store only physical
   addresses (`kernel_cr3`) and always convert with `paging_map_phys()` at the
   point of use (`kernel_pml4`, `kernel_pdpt`, PD copies in
   `paging_space_create`).
3. Keep `paging_phys_ptr()`/`paging_zero_frame()` using the alias only after the
   alias is fully installed, or make them alias-aware from the first call by
   constructing the alias from the static PD.
4. Audit `vmm.c` (SVM H2/H3) for identity-map assumptions: it runs in the kernel
   CR3 at boot, where identity still works, but VMCB/NPT frames must be addressed
   by physical address if anything dereferences them from a user space.
5. Then run the test plan above (e2e green before rudy, then `print(1+1)`).

The experiment was reverted; the tree is back to the round-7 state (e2e PASS 42 /
SKIP 1 / FAIL 0, static Rudy loads and starts but its allocator still fails).


## Round-9 resolution (landed)

The alias was finally installed with these decisions:

* **Static 4 KiB PD** (`g_alias_pd[512]`, `__attribute__((aligned(4096)))` in
  `.bss`) referenced by `PDPT[2]`. No frame allocation, so it can run at the very
  start of `paging_init`; `g_alias_ready` only enables alias pointer conversion
  after that.
* `paging_map_phys(phys) = 0x80000000 + phys` for phys < 1 GiB (covers the
  12..16 MiB table pool and the 64..192 MiB frame pool). All kernel frame and
  page-table dereferences go through it.
* `0x80000000` sits above `USER_LIMIT` (1 GiB) and below the framebuffer/e1000
  BARs (>3.75 GiB), so neither userspace nor MMIO is disturbed.
* The bigger surprise was outside paging: **`.bss` had grown into the legacy VGA
  hole**. `.bss` now lives at 1 MiB and the ramfs arena at 1.25 MiB - `0xA0000`
  to `0xFFFFF` must never host kernel data (VGA and BIOS ROM shadow).
* SVM selftest still passes with the alias (e2e `svm guest` checks green), so
  `vmm.c`'s identity usage at boot is compatible.

Result: the static Rudy interpreter runs a `.rdy` script on RudyOS (see
RUDY-ON-RUDYOS.md) and the full e2e suite is green: 46 PASS / 1 SKIP / 0 FAIL.
