/* Host-side test for os/kernel/paging.c (v0.4 frame allocator + page spaces).
 *
 * Build and run inside WSL/Linux from the repo root:
 *   gcc -std=c11 -O2 -I os/include os/tests/paging_test.c os/kernel/paging.c \
 *       -o /tmp/paging_test
 *   /tmp/paging_test
 *
 * paging.c is compiled without -ffreestanding here, so it backs its 4 KiB pool
 * with a static array and treats "physical" frame addresses as ordinary host
 * pointers; the test supplies the privileged pieces paging.c cannot run hosted:
 *   - paging_space_current(): a synthetic boot identity map
 *     (PML4 -> PDPT -> four PDs, 2 MiB pages, first 4 GiB).
 * 2 MiB frames are only ever stored in page-table entries, never dereferenced,
 * so plain frame numbers are enough for those.
 *
 * Exits 0 when every check passes, 1 otherwise.
 */

#include <stdio.h>
#include <string.h>

#include "../include/rudyos.h"
#include "../include/paging.h"

/* Page-table bits used by the fixtures (duplicated from paging.c on purpose:
 * the test inspects raw entries rather than the implementation's internals). */
#define T_PRESENT 0x001ULL
#define T_RW      0x002ULL
#define T_USER    0x004ULL
#define T_PS      0x080ULL
#define T_ADDR    0x000FFFFFFFFFF000ULL
#define T_ADDR_2M 0x000FFFFFFFE00000ULL

#define T_2M      PAGING_2M
#define T_1G      PAGING_1G
#define T_16M     PAGING_2M_BASE
#define TOP_24M   0x01800000ULL          /* 16 MiB + four 2 MiB frames */

/* ----------------------------------------------------- synthetic boot map */

static u64 k_pml4[512] __attribute__((aligned(4096)));
static u64 k_pdpt[512] __attribute__((aligned(4096)));
static u64 k_pd[4][512] __attribute__((aligned(4096)));

u64 paging_space_current(void)
{
    return (u64)(usize)k_pml4;
}

static void build_kernel_identity_map(void)
{
    unsigned pd, i;

    for (pd = 0; pd < 4; pd++) {
        for (i = 0; i < 512; i++) {
            u64 phys = ((u64)pd * 512 + i) * T_2M;
            k_pd[pd][i] = phys | T_PRESENT | T_RW | T_PS;
        }
        k_pdpt[pd] = (u64)(usize)&k_pd[pd][0] | T_PRESENT | T_RW;
    }
    for (i = 0; i < 512; i++) k_pml4[i] = 0;
    k_pml4[0] = (u64)(usize)k_pdpt | T_PRESENT | T_RW;
}

/* ------------------------------------------------------------- helpers */

static int checks;
static int failures;

static void check(int cond, const char *what)
{
    checks++;
    if (cond) {
        printf("PASS %s\n", what);
    } else {
        failures++;
        printf("FAIL %s\n", what);
    }
}

static u64 *tbl(u64 phys)
{
    return (u64 *)(usize)(phys & T_ADDR);
}

static u64 *pml4_of(u64 cr3)
{
    return tbl(cr3);
}

static u64 *pdpt_of(u64 cr3)
{
    return tbl(pml4_of(cr3)[0]);
}

static u64 *pd_of(u64 cr3, unsigned index)
{
    return tbl(pdpt_of(cr3)[index]);
}

static u64 *pde_of(u64 cr3, u64 vaddr)
{
    u64 *pdpt = pdpt_of(cr3);
    u64 *pd = tbl(pdpt[(vaddr >> 30) & 0x1FF]);
    return &pd[(vaddr >> 21) & 0x1FF];
}

static int frame_all_zero(u64 phys, unsigned size)
{
    const unsigned char *p = (const unsigned char *)(usize)phys;
    unsigned i;
    for (i = 0; i < size; i++) {
        if (p[i] != 0) return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ main */

int main(void)
{
    static u64 frames4k[PAGING_4K_FRAMES];
    u64 cr3, cr3b, kernel_cr3;
    u64 f0, f1, f2, f3, f4;
    u64 uf, rf, kf;
    u64 frame4k, reused;
    u64 pdpt_phys, pd_phys[4];
    unsigned i, j, n;
    int ok;

    build_kernel_identity_map();

    /* ------------------------------------------------ 2 MiB frame allocator */
    printf("== 2 MiB frame allocator ==\n");
    paging_init(TOP_24M);                  /* [16 MiB, 24 MiB) => 4 frames */

    f0 = paging_alloc_2m();
    f1 = paging_alloc_2m();
    f2 = paging_alloc_2m();
    f3 = paging_alloc_2m();

    check(f0 != 0 && f1 != 0 && f2 != 0 && f3 != 0,
          "alloc_2m returns frames while the pool has room");
    check((f0 & (T_2M - 1)) == 0 && (f1 & (T_2M - 1)) == 0 &&
          (f2 & (T_2M - 1)) == 0 && (f3 & (T_2M - 1)) == 0,
          "2 MiB frames are 2 MiB aligned");
    check(f0 == T_16M, "first 2 MiB frame is the pool base (16 MiB)");
    check(f0 != f1 && f1 != f2 && f2 != f3 && f0 != f2 && f0 != f3 &&
          f1 != f3, "allocated 2 MiB frames are distinct");
    check(f3 == T_16M + 3 * T_2M, "frames are drawn in order from 16 MiB");
    check(paging_alloc_2m() == 0, "2 MiB pool exhaustion returns 0");

    check(paging_free_2m(f2) == 0, "free_2m accepts an allocated frame");
    check(paging_free_2m(f2) == -1, "double free_2m returns -1 (no-op)");
    f4 = paging_alloc_2m();
    check(f4 == f2, "freed 2 MiB frame is handed out again");
    check(paging_free_2m(0) == -1, "free_2m(0) is rejected");
    check(paging_free_2m(T_16M + 0x1000ULL) == -1,
          "unaligned free_2m is rejected");
    check(paging_free_2m(T_16M - T_2M) == -1,
          "free_2m below the pool is rejected");
    check(paging_free_2m(T_16M + 4 * T_2M) == -1,
          "free_2m above the pool is rejected");

    check(paging_free_2m(f0) == 0 && paging_free_2m(f1) == 0 &&
          paging_free_2m(f3) == 0 && paging_free_2m(f4) == 0,
          "all 2 MiB frames can be returned to the pool");
    check(paging_alloc_2m() == T_16M, "2 MiB pool recovers after frees");
    check(paging_free_2m(T_16M) == 0, "recovered frame frees cleanly");

    /* ---------------------------------------------- 4 KiB page-table frames */
    printf("== 4 KiB page-table frames ==\n");
    paging_init(TOP_24M);

    frame4k = paging_alloc_frame4k();
    check(frame4k != 0, "alloc_frame4k returns a frame");
    check((frame4k & 0xFFFULL) == 0, "4 KiB frame is 4 KiB aligned");
    check(frame_all_zero(frame4k, 4096), "fresh 4 KiB frame is zeroed");
    memset((void *)(usize)frame4k, 0xAA, 4096);

    check(paging_free_frame4k(frame4k) == 0, "free_frame4k accepts a frame");
    check(paging_free_frame4k(frame4k) == -1,
          "double free_frame4k returns -1 (no-op)");
    reused = paging_alloc_frame4k();
    check(reused == frame4k, "first-fit reuses the freed 4 KiB frame");
    check(frame_all_zero(reused, 4096), "reused 4 KiB frame is zeroed again");
    check(paging_free_frame4k(0) == -1, "free_frame4k(0) is rejected");
    check(paging_free_frame4k(frame4k + 1) == -1,
          "unaligned free_frame4k is rejected");
    check(paging_free_frame4k(reused) == 0, "frame frees before exhaustion");

    n = 0;
    while (n < PAGING_MAX_2M) {
        u64 f = paging_alloc_frame4k();
        if (f == 0) break;
        frames4k[n++] = f;
    }
    check(n == PAGING_4K_FRAMES,
          "4 KiB pool holds PAGING_4K_FRAMES frames");
    check(paging_alloc_frame4k() == 0, "4 KiB pool exhaustion returns 0");

    cr3 = 0xDEADBEEFULL;
    check(paging_space_create(&cr3) == -1,
          "space_create fails cleanly when the 4 KiB pool is empty");
    check(cr3 == 0, "failed space_create clears *cr3_out");

    ok = 1;
    for (i = 0; i < n; i++) {
        if (paging_free_frame4k(frames4k[i]) != 0) ok = 0;
    }
    check(ok, "every 4 KiB frame can be freed");
    reused = paging_alloc_frame4k();
    check(reused != 0, "4 KiB pool recovers after frees");
    check(paging_free_frame4k(reused) == 0, "recovered 4 KiB frame frees");

    /* ------------------------------------------------- per-process spaces */
    printf("== per-process address spaces ==\n");
    paging_init(TOP_24M);
    kernel_cr3 = paging_space_current();

    check(paging_space_create(NULL) == -1, "space_create(NULL) is rejected");
    check(paging_space_create(&cr3) == 0 && cr3 != 0,
          "space_create succeeds");
    check((cr3 & 0xFFFULL) == 0, "space CR3 is a 4 KiB-aligned frame");
    check(cr3 != kernel_cr3, "space has its own PML4 frame");

    check((pml4_of(cr3)[0] & T_PRESENT) != 0, "new PML4[0] is present");
    check((pml4_of(cr3)[0] & T_ADDR) != (pml4_of(kernel_cr3)[0] & T_ADDR),
          "PML4[0] points at the space's own PDPT");
    ok = 1;
    for (i = 1; i < 512; i++) {
        if (pml4_of(cr3)[i] != pml4_of(kernel_cr3)[i]) ok = 0;
    }
    check(ok, "kernel PML4 entries 1..511 are copied unchanged");

    ok = 1;
    for (i = 0; i < 4; i++) {
        u64 *dpd = pd_of(cr3, i);
        u64 *kpd = pd_of(kernel_cr3, i);
        if ((pdpt_of(cr3)[i] & T_ADDR) == (pdpt_of(kernel_cr3)[i] & T_ADDR))
            ok = 0;
        if ((pdpt_of(cr3)[i] & (T_PRESENT | T_RW)) != (T_PRESENT | T_RW))
            ok = 0;
        if (memcmp(dpd, kpd, 4096) != 0) ok = 0;
    }
    check(ok, "four private PDs are copies of the kernel PDs");

    ok = 1;
    for (i = 0; i < 4; i++) {
        u64 *dpd = pd_of(cr3, i);
        for (j = 0; j < 512; j++) {
            if (dpd[j] & T_USER) ok = 0;
        }
    }
    check(ok, "a fresh space exposes no user pages");

    check(paging_translate(cr3, 0x200000ULL) == 0x200000ULL,
          "kernel 2 MiB identity mapping survives in the new space");
    check(paging_translate(cr3, T_1G - T_2M) == T_1G - T_2M,
          "identity mapping survives at 1 GiB - 2 MiB");
    check(paging_translate(cr3, PAGING_IDENTITY_TOP - T_2M) ==
              PAGING_IDENTITY_TOP - T_2M,
          "identity mapping survives at 4 GiB - 2 MiB");
    check(paging_translate(cr3, PAGING_IDENTITY_TOP) == 0,
          "nothing is mapped above the 4 GiB identity map");
    check(paging_translate(0, 0x200000ULL) == 0,
          "translate with CR3 0 reports no mapping");

    /* user image page at USER_BASE = 0x400000 */
    uf = paging_alloc_2m();
    rf = paging_alloc_2m();
    kf = paging_alloc_2m();
    check(uf != 0 && rf != 0 && kf != 0, "2 MiB frames for the space exist");

    check(paging_map_2m(cr3, USER_BASE, uf, 1) == 0,
          "user page maps at USER_BASE (0x400000)");
    check(paging_translate(cr3, USER_BASE) == uf,
          "translate returns the mapped physical frame");
    check(paging_translate(cr3, USER_BASE + T_2M - 1) == uf + T_2M - 1,
          "translate preserves the low 21 bits (offset 2 MiB - 1)");
    check(paging_translate(cr3, USER_BASE + 0x012345ULL) == uf + 0x012345ULL,
          "translate preserves an arbitrary low-21-bit offset");
    check((*pde_of(cr3, USER_BASE) &
           (T_PRESENT | T_PS | T_USER | T_RW)) ==
              (T_PRESENT | T_PS | T_USER | T_RW),
          "user PD entry is present, 2 MiB, user and writable");
    check((pml4_of(cr3)[0] & T_USER) != 0 &&
              (pdpt_of(cr3)[0] & T_USER) != 0,
          "upper levels allow user access to the mapped page");

    check(paging_map_2m(cr3, USER_BASE + T_2M, rf, 0) == 0,
          "read-only user page maps");
    check((*pde_of(cr3, USER_BASE + T_2M) & T_RW) == 0,
          "read-only mapping has no RW bit");

    check(paging_map_2m(cr3, 0x200000ULL, kf, 1) == 0,
          "kernel range remaps (below USER_BASE)");
    check((*pde_of(cr3, 0x200000ULL) & T_USER) == 0,
          "kernel PD entry stays supervisor-only");
    check(paging_translate(cr3, 0x200000ULL) == kf,
          "kernel override translates to its frame");
    check(paging_translate(kernel_cr3, 0x200000ULL) == 0x200000ULL,
          "the boot space is not modified by another space's map");

    check(paging_map_2m(cr3, T_1G, uf, 1) == -1,
          "map_2m rejects vaddr >= 1 GiB");
    check(paging_map_2m(cr3, 0x400001ULL, uf, 1) == -1,
          "map_2m rejects an unaligned vaddr");
    check(paging_map_2m(cr3, 0x800000ULL, uf + 0x1000ULL, 1) == -1,
          "map_2m rejects an unaligned physical frame");

    check(paging_unmap_2m(cr3, USER_BASE) == 0, "unmap_2m removes a page");
    check(paging_translate(cr3, USER_BASE) == 0,
          "unmapped page translates to 0");
    check(paging_unmap_2m(cr3, USER_BASE) == -1,
          "double unmap_2m returns -1 (no-op)");
    check(paging_unmap_2m(cr3, T_1G) == -1,
          "unmap_2m rejects vaddr >= 1 GiB");
    check(paging_unmap_2m(cr3, USER_BASE + 1) == -1,
          "unmap_2m rejects an unaligned vaddr");

    /* a second space must be independent of the first */
    check(paging_space_create(&cr3b) == 0, "second space_create succeeds");
    check(paging_map_2m(cr3b, USER_BASE, rf, 1) == 0,
          "second space maps USER_BASE independently");
    check(paging_translate(cr3, USER_BASE + T_2M) == rf &&
              paging_translate(cr3b, USER_BASE) == rf,
          "both spaces translate their own entries");
    paging_space_destroy(cr3b);
    check(paging_translate(cr3, USER_BASE + T_2M) == rf,
          "destroying one space leaves the other intact");

    check(paging_space_create(&cr3b) == 0, "space_create works after a destroy");
    paging_space_destroy(cr3b);

    /* destroy returns the six table frames to the 4 KiB pool */
    pdpt_phys = pml4_of(cr3)[0] & T_ADDR;
    for (i = 0; i < 4; i++) pd_phys[i] = pdpt_of(cr3)[i] & T_ADDR;
    paging_space_destroy(cr3);
    check(paging_free_frame4k(cr3) == -1,
          "space_destroy returned the PML4 frame to the pool");
    check(paging_free_frame4k(pdpt_phys) == -1,
          "space_destroy returned the PDPT frame to the pool");
    ok = 1;
    for (i = 0; i < 4; i++) {
        if (paging_free_frame4k(pd_phys[i]) != -1) ok = 0;
    }
    check(ok, "space_destroy returned the four PD frames to the pool");

    paging_space_destroy(paging_space_current());
    check(paging_translate(paging_space_current(), 0x200000ULL) == 0x200000ULL,
          "space_destroy(current) leaves the live kernel map alone");
    check(paging_alloc_frame4k() != 0,
          "4 KiB pool still works after the destroy guard");

    check(paging_free_2m(uf) == 0 && paging_free_2m(rf) == 0 &&
              paging_free_2m(kf) == 0,
          "2 MiB user frames are freed by the caller, not by destroy");

    /* ------------------------------------------------------------ summary */
    if (failures != 0) {
        printf("\nFAIL paging: %d of %d checks failed\n", failures, checks);
        return 1;
    }
    printf("\nPASS paging: %d checks\n", checks);
    return 0;
}
