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
