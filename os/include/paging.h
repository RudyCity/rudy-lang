/* RudyOS v0.4 -- physical frame allocator and per-process page spaces.
 *
 * The kernel runs in the 4 GiB identity map of 2 MiB pages built by
 * boot/stage2.S (PML4 at 0x1000 -> PDPT at 0x2000 -> four PDs at
 * 0x3000..0x6FFF), so every physical address below 4 GiB can be dereferenced
 * directly. paging.c relies on that: "physical address" values are kernel
 * pointers and the page tables themselves are reached through the identity
 * map.
 *
 * Physical layout carved out by paging_init(usable_top):
 *
 *   0x00000000 .. 0x00100000   real-mode IVT/BDA, boot tables (0x1000..0x6FFF),
 *                              kernel image (loaded at 0x10000)
 *   0x00C00000 .. 0x01000000   page-table frames: 1024 x 4 KiB (4 MiB pool)
 *                              used only by paging_alloc_frame4k()
 *   0x01000000 .. usable_top   2 MiB frames (rounded down to a 2 MiB multiple)
 *                              used only by paging_alloc_2m()
 *
 * usable_top is clamped to 4 GiB (PAGING_IDENTITY_TOP), the extent of the
 * identity map, and [PAGING_2M_BASE, usable_top) is assumed to be contiguous
 * usable RAM (that is what the `usable_top` argument means). Everything above
 * the boot-time low memory (boot tables + kernel image, well below 12 MiB) is
 * handed out by the two pools; nothing else is reserved.
 *
 * Return conventions: allocators return 0 on exhaustion. The free/unmap
 * functions return 0 on success and -1 for an invalid, out-of-range, not
 * present or already-free frame/page, so a double free/unmap is a detected
 * no-op rather than corruption.
 *
 * NOTE: os/docs/V0.4-PLAN.md lists paging_free_2m / paging_free_frame4k /
 * paging_unmap_2m as returning void. They return int here because rejecting a
 * double free with -1 is part of the v0.4 task contract and has to be
 * observable by callers and by os/tests/paging_test.c.
 *
 * v0.3 compatibility: the legacy single-space user windows live in the same
 * physical address range (brk window 6..16 MiB, mmap window 16..64 MiB, the
 * ATA app image at 192 MiB). v0.4 must stop identity-mapping user memory and
 * map allocated 2 MiB frames into each process space instead; until then the
 * boot demos and the pools compete for that physical range.
 */
#ifndef PAGING_H
#define PAGING_H

#include "rudyos.h"

#define PAGING_2M   0x200000ULL
#define PAGING_1G   0x40000000ULL

/* Frame-pool layout (see the file comment above). */
#define PAGING_4K_BASE       0x00C00000ULL                    /* 12 MiB */
#define PAGING_4K_BYTES      0x00400000ULL                    /* 4 MiB    */
#define PAGING_4K_FRAMES     1024u
#define PAGING_2M_BASE       0x04000000ULL                    /* 64 MiB */
#define PAGING_ALIAS_BASE    0x80000000ULL   /* kernel alias: ALIAS_BASE+phys */
#define PAGING_ALIAS_PHYS_MAX 0x40000000ULL  /* alias covers physical 0..1 GiB */
#define PAGING_MAX_2M        2048u                            /* 4 GiB worth */
#define PAGING_IDENTITY_TOP  0x100000000ULL                   /* 4 GiB */

/* Reset both frame pools to [PAGING_4K_BASE, 16 MiB) and [16 MiB, usable_top).
 * Call once during boot, before any allocation. Calling it again discards all
 * outstanding allocations (the host test uses that to reset fixture state). */
void paging_init(u64 usable_top);

/* 2 MiB physical frame, 2 MiB aligned and identity-mapped, 0 on OOM.
 * The frame contents are not initialised (callers map/load it themselves). */
u64  paging_alloc_2m(void);
int  paging_free_2m(u64 phys);        /* 0 ok, -1 invalid/already free */

/* 4 KiB physical frame for page tables, zeroed and identity-mapped,
 * 0 on OOM. */
u64  paging_alloc_frame4k(void);
int  paging_free_frame4k(u64 phys);   /* 0 ok, -1 invalid/already free */

/* A user address space: owns a PML4 + PDPT + four PDs that mirror the
 * kernel's 4 GiB identity map for supervisor pages, and can override 2 MiB
 * entries in the low 1 GiB with per-process physical frames.
 *
 * All six table frames come from the 4 KiB pool. The kernel PML4 is copied in
 * full (all 512 entries) and PML4[0] is then repointed at the space's own
 * PDPT, whose four entries point at copies of the kernel's four PDs. U/S bits
 * are cleared on every copied PD entry, so a fresh space exposes no user
 * pages: per-process user pages must be installed with paging_map_2m(). */
int  paging_space_create(u64 *cr3_out);
void paging_space_destroy(u64 cr3);   /* frees the six table frames only */
u64  paging_space_current(void);      /* reads CR3 (host test stubs this) */
void paging_space_load(u64 cr3);      /* writes CR3: switches space + TLB */

/* Translate vaddr through the 2 MiB-page tables of `cr3`; the low 21 bits of
 * vaddr are preserved. Returns 0 when the page is not present (or when the
 * tables use 4 KiB leaf pages, which this kernel does not). */
u64  paging_translate(u64 cr3, u64 vaddr);

/* 1 when vaddr is a present, user-accessible 2 MiB page in cr3 (U/S set on
 * PML4, PDPT and PD); 0 for supervisor/absent pages. Fresh spaces inherit the
 * kernel identity map with U/S cleared, so "present" alone is not enough. */
int  paging_is_user(u64 cr3, u64 vaddr);

/* Enumerate the user-accessible 2 MiB pages of a space: start with *vaddr =
 * USER_BASE, advance by PAGING_2M after each hit. 0 = found, -1 = done. */
int  paging_user_page_next(u64 cr3, u64 *vaddr);

/* Install/remove a 2 MiB mapping for vaddr < 1 GiB. `phys` must be 2 MiB
 * aligned and vaddr 2 MiB aligned. User ranges (vaddr >= USER_BASE) get the
 * U/S bit on the PD entry and on the PML4/PDPT entries above it; kernel
 * ranges always stay supervisor-only. writable=0 creates a read-only page. */
int  paging_map_2m(u64 cr3, u64 vaddr, u64 phys, int writable);

/* Kernel pointer for a physical RAM address (alias window at 2 GiB). Kernel
 * code must use this instead of the identity address for every frame or page
 * table: a process may map the identity address of that frame to its own data
 * (the 27 MB static-Rudy image does exactly that). */
void *paging_map_phys(u64 phys);
int  paging_unmap_2m(u64 cr3, u64 vaddr);  /* 0 ok, -1 out of range/absent */

#endif /* PAGING_H */
