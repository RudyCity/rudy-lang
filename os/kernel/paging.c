/* RudyOS v0.4 -- physical frame allocator and per-process page spaces.
 *
 * See os/include/paging.h for the physical layout and the API contract.
 *
 * Everything is 2 MiB pages: the boot identity map has no 4 KiB leaf pages, so
 * page tables are the only consumers of the 4 KiB pool, and 4 KiB mappings are
 * not representable (paging_translate/paging_map_2m are 2 MiB-only by design).
 *
 * The host unit test (os/tests/paging_test.c) compiles this file normally, i.e.
 * without -ffreestanding, so __STDC_HOSTED__ is 1. In that mode the 4 KiB pool
 * is backed by a static array and the privileged instructions (mov %cr3,
 * cli/sti) are compiled out: "physical" frame addresses are ordinary host
 * memory addresses, and the test provides paging_space_current(). The kernel
 * build (-ffreestanding, __STDC_HOSTED__ == 0) uses the real layout and the
 * real CR3 accessors.
 */
#include "paging.h"

#if defined(__STDC_HOSTED__) && __STDC_HOSTED__
#define PAGING_HOSTED 1
#else
#define PAGING_HOSTED 0
#endif

/* ---- page-table bits (Intel SDM Vol. 3A, 4-level paging, 2 MiB leaf) ---- */
#define PTE_PRESENT   0x001ULL
#define PTE_RW        0x002ULL
#define PTE_USER      0x004ULL
#define PTE_PS        0x080ULL   /* PS bit at PD level: 2 MiB leaf entry */
#define PTE_ADDR      0x000FFFFFFFFFF000ULL   /* table/4K physical base */
#define PTE_ADDR_2M   0x000FFFFFFFE00000ULL   /* 2 MiB physical base */

#define PAGING_FRAME_SIZE 4096ULL

/* ------------------------------------------------------------------ state */

static u64 g_2m_base;                       /* == PAGING_2M_BASE once initialised */
static u32 g_2m_count;                      /* frames in [base, base + count*2M) */
static u32 g_2m_cursor;                     /* next-fit start index */
static u64 g_2m_used[PAGING_MAX_2M / 64];   /* 1 = allocated */

static u64 g_4k_base;
static u32 g_4k_count;
static u32 g_4k_cursor;
static u64 g_4k_used[PAGING_4K_FRAMES / 64]; /* 1 = allocated */

#if PAGING_HOSTED
/* Hosted unit test: stand-in physical memory for the 4 KiB pool. The 2 MiB
 * frames are never dereferenced by this file (only their addresses are stored
 * in page tables), so they need no backing store. */
static u8 g_host_4k_pool[PAGING_4K_FRAMES * PAGING_FRAME_SIZE]
    __attribute__((aligned(4096)));
#endif

/* --------------------------------------------------------- interrupt guard
 * The scheduler may preempt a syscall in the middle of an allocation and run a
 * task that allocates too, so the bitmaps are updated with interrupts off.
 * paging_init runs before the scheduler exists; it does not need the guard. */
static u64 paging_irq_save(void)
{
#if PAGING_HOSTED
    return 0;
#else
    u64 flags;
    __asm__ volatile ("pushfq; popq %0; cli" : "=r" (flags) :: "memory", "cc");
    return flags;
#endif
}

static void paging_irq_restore(u64 flags)
{
#if PAGING_HOSTED
    (void)flags;
#else
    __asm__ volatile ("pushq %0; popfq" :: "r" (flags) : "memory", "cc");
#endif
}

/* ------------------------------------------------------ physical accessors */

/* Kernel alias for physical RAM. PDPT[2] (vaddr 2..3 GiB, above USER_LIMIT
 * and below the MMIO window) points at this static PD whose 512 entries map
 * physical 0..1 GiB with 2 MiB supervisor pages. A static PD avoids allocating
 * a frame through allocators that already go through this alias. */
static int g_alias_ready;
static u64 g_alias_pd[512] __attribute__((aligned(PAGING_FRAME_SIZE)));

void *paging_map_phys(u64 phys)
{
    if (!g_alias_ready) return (void *)(usize)phys;   /* before paging_init */
    if (phys >= PAGING_ALIAS_PHYS_MAX) return NULL;
    return (void *)(usize)(PAGING_ALIAS_BASE + phys);
}

static u64 *paging_phys_ptr(u64 phys)
{
    return (u64 *)paging_map_phys(phys);
}

static void paging_zero_frame(u64 phys)
{
    memset(paging_map_phys(phys), 0, (usize)PAGING_FRAME_SIZE);
}

/* Install the alias from the boot page tables. Runs first in paging_init, so it
 * must not allocate: it reads the live tables through the identity map (valid
 * at boot) and points PDPT[2] at the static PD. */
static void paging_alias_init(void)
{
    u64 cr3 = paging_space_current();
    u64 *pml4 = (u64 *)(usize)(cr3 & PTE_ADDR);
    u64 *pdpt;
    u32 k;

    if (cr3 == 0 || (pml4[0] & PTE_PRESENT) == 0) return;
    pdpt = (u64 *)(usize)(pml4[0] & PTE_ADDR);
    for (k = 0; k < 512; k++) {
        g_alias_pd[k] = ((u64)k * PAGING_2M) | PTE_PRESENT | PTE_RW | PTE_PS;
    }
    pdpt[2] = ((u64)(usize)g_alias_pd) | PTE_PRESENT | PTE_RW;
    g_alias_ready = 1;
    paging_space_load(cr3 & PTE_ADDR);            /* flush the new entries */
}

/* --------------------------------------------------------------- paging_init */

void paging_init(u64 usable_top)
{
    u64 top = usable_top;
    u64 pool_end;

    if (top > PAGING_IDENTITY_TOP) top = PAGING_IDENTITY_TOP;

    paging_alias_init();

    /* 2 MiB pool: [16 MiB, top) rounded down to a 2 MiB multiple. */
    g_2m_base  = PAGING_2M_BASE;
    g_2m_count = 0;
    g_2m_cursor = 0;
    if (top > PAGING_2M_BASE) {
        u64 ftop2 = (top > 0x08000000ULL) ? 0x08000000ULL : top;
        u64 frames = (ftop2 - PAGING_2M_BASE) / PAGING_2M;
        if (frames > (u64)PAGING_MAX_2M) frames = (u64)PAGING_MAX_2M;
        g_2m_count = (u32)frames;
    }
    memset(g_2m_used, 0, sizeof(g_2m_used));

    /* 4 KiB pool: [12 MiB, 16 MiB), clipped to the usable memory top. */
    g_4k_base   = PAGING_4K_BASE;
    g_4k_count  = 0;
    g_4k_cursor = 0;
    pool_end    = PAGING_4K_BASE + PAGING_4K_BYTES;
    if (top > PAGING_4K_BASE) {
        u64 end = (top < pool_end) ? top : pool_end;
        g_4k_count = (u32)((end - PAGING_4K_BASE) / PAGING_FRAME_SIZE);
    }
    memset(g_4k_used, 0, sizeof(g_4k_used));

#if PAGING_HOSTED
    /* Hosted test: point the pool at real host memory; its size is fixed. */
    g_4k_base  = (u64)(usize)g_host_4k_pool;
    g_4k_count = PAGING_4K_FRAMES;
#endif
}

/* ----------------------------------------------------------- 2 MiB allocator */

u64 paging_alloc_2m(void)
{
    u64 addr = 0;
    u64 flags;

    flags = paging_irq_save();
    if (g_2m_count != 0) {
        u32 i;
        for (i = 0; i < g_2m_count; i++) {
            u32 idx = g_2m_cursor + i;
            if (idx >= g_2m_count) idx -= g_2m_count;
            if (g_2m_used[idx >> 6] & (1ULL << (idx & 63))) continue;
            g_2m_used[idx >> 6] |= 1ULL << (idx & 63);
            g_2m_cursor = idx + 1;
            if (g_2m_cursor >= g_2m_count) g_2m_cursor = 0;
            addr = g_2m_base + (u64)idx * PAGING_2M;
            break;
        }
    }
    paging_irq_restore(flags);
    return addr;
}

int paging_free_2m(u64 phys)
{
    u32 idx;
    u64 flags;

    if (phys == 0) return -1;
    if (phys & (PAGING_2M - 1)) return -1;          /* not 2 MiB aligned */
    if (phys < g_2m_base) return -1;                /* below the pool */
    idx = (u32)((phys - g_2m_base) / PAGING_2M);
    if (idx >= g_2m_count) return -1;               /* above the pool */

    flags = paging_irq_save();
    if (!(g_2m_used[idx >> 6] & (1ULL << (idx & 63)))) {
        paging_irq_restore(flags);
        return -1;                                  /* double free / not ours */
    }
    g_2m_used[idx >> 6] &= ~(1ULL << (idx & 63));
    if (idx < g_2m_cursor) g_2m_cursor = idx;
    paging_irq_restore(flags);
    return 0;
}

/* ---------------------------------------------------------- 4 KiB allocator */

u64 paging_alloc_frame4k(void)
{
    u64 addr = 0;
    u64 flags;

    flags = paging_irq_save();
    if (g_4k_count != 0) {
        u32 i;
        for (i = 0; i < g_4k_count; i++) {
            u32 idx = g_4k_cursor + i;
            if (idx >= g_4k_count) idx -= g_4k_count;
            if (g_4k_used[idx >> 6] & (1ULL << (idx & 63))) continue;
            g_4k_used[idx >> 6] |= 1ULL << (idx & 63);
            g_4k_cursor = idx + 1;
            if (g_4k_cursor >= g_4k_count) g_4k_cursor = 0;
            addr = g_4k_base + (u64)idx * PAGING_FRAME_SIZE;
            break;
        }
    }
    paging_irq_restore(flags);

    /* Zero outside the guard: the frame is ours now, preemption is harmless. */
    if (addr != 0) paging_zero_frame(addr);
    return addr;
}

int paging_free_frame4k(u64 phys)
{
    u32 idx;
    u64 flags;

    if (phys == 0) return -1;
    if (phys & (PAGING_FRAME_SIZE - 1)) return -1;  /* not 4 KiB aligned */
    if (phys < g_4k_base) return -1;
    idx = (u32)((phys - g_4k_base) / PAGING_FRAME_SIZE);
    if (idx >= g_4k_count) return -1;

    flags = paging_irq_save();
    if (!(g_4k_used[idx >> 6] & (1ULL << (idx & 63)))) {
        paging_irq_restore(flags);
        return -1;                                  /* double free / not ours */
    }
    g_4k_used[idx >> 6] &= ~(1ULL << (idx & 63));
    if (idx < g_4k_cursor) g_4k_cursor = idx;
    paging_irq_restore(flags);
    return 0;
}

/* --------------------------------------------------------- page-table walk */

/* Walk PML4 -> PDPT -> PD for `vaddr` in the space rooted at `cr3`. On success
 * stores the address of each level's entry (so callers can update U/S on the
 * upper levels) and returns 0. Fails when a level is absent or already holds a
 * 2 MiB/1 GiB leaf where a table is expected. */
static int paging_walk(u64 cr3, u64 vaddr,
                       u64 **pml4e_out, u64 **pdpte_out, u64 **pde_out)
{
    u64 *pml4;
    u64 *pdpt;
    u64 *pd;
    u64 pml4i = (vaddr >> 39) & 0x1FF;
    u64 pdpti = (vaddr >> 30) & 0x1FF;
    u64 pdi   = (vaddr >> 21) & 0x1FF;
    u64 e;

    if (cr3 == 0) return -1;
    pml4 = paging_phys_ptr(cr3 & PTE_ADDR);

    e = pml4[pml4i];
    if ((e & (PTE_PRESENT | PTE_PS)) != PTE_PRESENT) return -1;  /* not a table */
    pdpt = paging_phys_ptr(e & PTE_ADDR);

    e = pdpt[pdpti];
    if ((e & (PTE_PRESENT | PTE_PS)) != PTE_PRESENT) return -1;
    pd = paging_phys_ptr(e & PTE_ADDR);

    *pml4e_out = &pml4[pml4i];
    *pdpte_out = &pdpt[pdpti];
    *pde_out   = &pd[pdi];
    return 0;
}

/* ---------------------------------------------------------------- CR3 / TLB */

#if !PAGING_HOSTED
/* The hosted unit test provides its own paging_space_current() stub (a
 * synthetic boot identity map), so this definition is kernel-build only. */
u64 paging_space_current(void)
{
    u64 cr3;
    __asm__ volatile ("mov %%cr3, %0" : "=r" (cr3));
    return cr3;
}
#endif

void paging_space_load(u64 cr3)
{
#if PAGING_HOSTED
    (void)cr3;
#else
    /* Reloading CR3 drops all non-global TLB entries: switch + flush. */
    __asm__ volatile ("mov %0, %%cr3" :: "r" (cr3) : "memory");
#endif
}

/* Flush only when the modified tables are the live ones; other spaces are not
 * in the TLB. (In the hosted test paging_space_load is a no-op.) */
static void paging_flush_if_current(u64 cr3)
{
    if ((cr3 & PTE_ADDR) != (paging_space_current() & PTE_ADDR)) return;
    paging_space_load(cr3 & PTE_ADDR);
}

/* ------------------------------------------------------------ address space */

int paging_space_create(u64 *cr3_out)
{
    u64 kernel_cr3;
    u64 *kernel_pml4;
    u64 *kernel_pdpt;
    u64 frames[6];
    u64 *pml4;
    u64 *pdpt;
    u32 i;
    u32 j;
    u32 got = 0;

    if (cr3_out == NULL) return -1;
    *cr3_out = 0;

    /* Snapshot the live kernel identity map: PML4 -> PDPT -> four PDs. */
    kernel_cr3 = paging_space_current();
    if (kernel_cr3 == 0) return -1;
    kernel_pml4 = paging_phys_ptr(kernel_cr3 & PTE_ADDR);
    if ((kernel_pml4[0] & (PTE_PRESENT | PTE_PS)) != PTE_PRESENT) return -1;
    kernel_pdpt = paging_phys_ptr(kernel_pml4[0] & PTE_ADDR);
    for (i = 0; i < 4; i++) {
        if ((kernel_pdpt[i] & (PTE_PRESENT | PTE_PS)) != PTE_PRESENT) return -1;
    }

    /* All-or-nothing: take all six table frames or fail cleanly. */
    for (i = 0; i < 6; i++) {
        frames[i] = paging_alloc_frame4k();
        if (frames[i] == 0) break;
        got++;
    }
    if (got != 6) {
        for (i = 0; i < got; i++) (void)paging_free_frame4k(frames[i]);
        return -1;
    }

    pml4 = paging_phys_ptr(frames[0]);
    pdpt = paging_phys_ptr(frames[1]);

    /* Copy the kernel PML4 (entries 1..511 are zero today; copying them keeps
     * any future supervisor mappings intact), then give entry 0 our own PDPT. */
    memcpy(pml4, kernel_pml4, (usize)PAGING_FRAME_SIZE);
    pml4[0] = (frames[1] & PTE_ADDR) | PTE_PRESENT | PTE_RW;

    /* Four private copies of the kernel PDs, wired into the new PDPT. */
    for (i = 0; i < 4; i++) {
        u64 *pd = paging_phys_ptr(frames[2 + i]);
        memcpy(pd, paging_phys_ptr(kernel_pdpt[i] & PTE_ADDR),
               (usize)PAGING_FRAME_SIZE);
        /* A fresh space must not inherit user access into the identity map:
         * per-process user pages are installed later with paging_map_2m(). */
        for (j = 0; j < 512; j++) pd[j] &= ~PTE_USER;
        pdpt[i] = (frames[2 + i] & PTE_ADDR) | PTE_PRESENT | PTE_RW;
    }

    *cr3_out = frames[0] & PTE_ADDR;
    return 0;
}

void paging_space_destroy(u64 cr3)
{
    u64 *pml4;
    u64 *pdpt;
    u32 i;

    if (cr3 == 0) return;
    /* Never unmap/free the tables that are currently loaded. */
    if ((cr3 & PTE_ADDR) == (paging_space_current() & PTE_ADDR)) return;

    pml4 = paging_phys_ptr(cr3 & PTE_ADDR);
    if ((pml4[0] & (PTE_PRESENT | PTE_PS)) != PTE_PRESENT) return;
    pdpt = paging_phys_ptr(pml4[0] & PTE_ADDR);

    for (i = 0; i < 4; i++) {
        if ((pdpt[i] & (PTE_PRESENT | PTE_PS)) != PTE_PRESENT) continue;
        (void)paging_free_frame4k(pdpt[i] & PTE_ADDR);
    }
    (void)paging_free_frame4k(pml4[0] & PTE_ADDR);
    (void)paging_free_frame4k(cr3 & PTE_ADDR);
    /* The six frames are back in the pool. 2 MiB user frames are NOT touched:
     * they belong to the caller (paging_free_2m). */
}

u64 paging_translate(u64 cr3, u64 vaddr)
{    u64 *pml4e;
    u64 *pdpte;
    u64 *pde;

    if (paging_walk(cr3, vaddr, &pml4e, &pdpte, &pde) != 0) return 0;
    (void)pml4e;
    (void)pdpte;
    if ((*pde & (PTE_PRESENT | PTE_PS)) != (PTE_PRESENT | PTE_PS)) return 0;
    return (*pde & PTE_ADDR_2M) | (vaddr & (PAGING_2M - 1));
}

int paging_map_2m(u64 cr3, u64 vaddr, u64 phys, int writable)
{
    u64 *pml4e;
    u64 *pdpte;
    u64 *pde;
    u64 flags;

    if (vaddr >= PAGING_1G) return -1;                     /* low 1 GiB only */
    if (vaddr & (PAGING_2M - 1)) return -1;                /* must be aligned */
    if (phys & (PAGING_2M - 1)) return -1;                 /* must be aligned */
    if (paging_walk(cr3, vaddr, &pml4e, &pdpte, &pde) != 0) return -1;

    flags = PTE_PRESENT | PTE_PS;
    if (writable) flags |= PTE_RW;

    if (vaddr >= USER_BASE) {
        /* User page: U/S has to be set on every level down to the leaf. */
        flags |= PTE_USER;
        *pml4e |= PTE_USER;
        *pdpte |= PTE_USER;
    } else {
        /* Kernel range: keep it supervisor-only even if the inherited entry
         * (copied from the boot space) had U/S set. */
        flags &= ~PTE_USER;
    }

    *pde = (phys & PTE_ADDR_2M) | flags;
    paging_flush_if_current(cr3);
    return 0;
}

/* True when vaddr resolves to a user-accessible 2 MiB page in `cr3`. A fresh
 * space inherits the kernel identity map with U/S cleared, so callers that
 * need a per-process page must check this rather than "is it present". */
int paging_is_user(u64 cr3, u64 vaddr)
{
    u64 *pml4e;
    u64 *pdpte;
    u64 *pde;

    if (paging_walk(cr3, vaddr, &pml4e, &pdpte, &pde) != 0) return 0;
    if ((*pde & (PTE_PRESENT | PTE_PS)) != (PTE_PRESENT | PTE_PS)) return 0;
    if (((*pml4e & PTE_USER) && (*pdpte & PTE_USER) && (*pde & PTE_USER)) == 0)
        return 0;
    return 1;
}

/* Iterate the user-accessible 2 MiB pages of a space. On the first call set
 * *vaddr to USER_BASE; each success returns 0 and leaves *vaddr at the page;
 * the caller advances by PAGING_2M before asking again. Returns -1 past 1 GiB. */
int paging_user_page_next(u64 cr3, u64 *vaddr)
{
    u64 va;
    if (vaddr == NULL) return -1;
    va = *vaddr;
    if (va < USER_BASE) va = USER_BASE;
    for (; va < PAGING_1G; va += PAGING_2M) {
        u64 *pml4e;
        u64 *pdpte;
        u64 *pde;
        if (paging_walk(cr3, va, &pml4e, &pdpte, &pde) != 0) continue;
        if (((*pde & (PTE_PRESENT | PTE_PS | PTE_USER)) !=
             (PTE_PRESENT | PTE_PS | PTE_USER))) continue;
        if (!(*pml4e & PTE_USER) || !(*pdpte & PTE_USER)) continue;
        *vaddr = va;
        return 0;
    }
    return -1;
}

int paging_unmap_2m(u64 cr3, u64 vaddr)
{
    u64 *pml4e;
    u64 *pdpte;
    u64 *pde;
    u64 old;

    if (vaddr >= PAGING_1G) return -1;
    if (vaddr & (PAGING_2M - 1)) return -1;
    if (paging_walk(cr3, vaddr, &pml4e, &pdpte, &pde) != 0) return -1;
    (void)pml4e;
    (void)pdpte;

    old = *pde;
    if ((old & (PTE_PRESENT | PTE_PS)) != (PTE_PRESENT | PTE_PS)) return -1;
    *pde = 0;
    paging_flush_if_current(cr3);
    return 0;
}
