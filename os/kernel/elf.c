/* RudyOS v0.2 - static ELF64 loader and ring-3 entry.
 *
 * Public interface (linked together with kernel/user.S):
 *
 *   int elf_exec(const char *path);
 *       Run a static ELF64 executable with argv[0] = "(app)" and argc = 1.
 *
 *   int elf_exec_argv(const char *path, const char *const argv[], int argc);
 *       Run a static ELF64 executable with a caller-supplied argv (argc must be
 *       0..ELF_MAX_ARGC and every argv[i] must be non-NULL; argv[0] is
 *       conventionally the program name). Looks the file up in ramfs,
 *       validates it as a static ELF64 executable, maps and copies its PT_LOAD
 *       segments into the identity-mapped user window, builds the SysV initial
 *       stack and jumps to ring 3 via enter_user().
 *
 * SysV initial stack built for the new process. It grows down from
 * USER_STACK_TOP; argc sits at the 16-byte-aligned initial RSP:
 *
 *   argc
 *   argv[0] .. argv[argc-1]      pointers to copies of the argv strings, which
 *                                are stored just below USER_STACK_TOP
 *   NULL                         argv terminator
 *   NULL                         envp[0] (no environment in RudyOS yet)
 *   AT_PAGESZ,   4096
 *   AT_ENTRY,    entry
 *   AT_PHDR,     mapped phdrs    these three are only present when the program
 *   AT_PHENT,    sizeof(phdr)    header table is actually part of a loaded
 *   AT_PHNUM,    e_phnum         PT_LOAD segment (see elf_phdr_vaddr())
 *   AT_NULL,     0
 *   0                            alignment pad, only when the qword count is odd
 *
 *   int user_map(u64 addr, u64 size, int user);
 *       Set (user != 0) or clear (user == 0) the U/S bit of the 2 MiB page
 *       table entries covering [addr, addr + size) and flush the TLB.
 *
 *   int elf_image_from_blob(const u8 *blob, u32 len, ElfImage *out);
 *       Pure parser: no ramfs, no I/O, no kprintf. Used by the host test,
 *       which #includes this file and provides stubs for the kernel calls.
 *
 * Globals exported for the syscall layer (kernel/gdt.c builds the int 0x80
 * gate; its SYS_EXIT handler runs:
 *
 *     g_user_exit_code = code;
 *     user_return(g_user_kernel_rsp, g_user_kernel_rip, code);
 *
 * so the kernel can resume the call chain that invoked elf_exec()):
 *
 *   u64          g_user_kernel_rsp;  kernel RSP captured just before enter_user
 *   u64          g_user_kernel_rip;  address of the resume label in elf_exec
 *   volatile u64 g_user_exit_code;   process exit status set by SYS_EXIT
 *
 * ElfImage is intentionally declared here (not in a public header) because only
 * this file and the host test use it. Layout of one PT_LOAD segment:
 *
 *   vaddr    - virtual address the segment must live at
 *   file_off - offset of the segment bytes inside the ELF blob
 *   filesz   - number of bytes to copy from the blob
 *   memsz    - total size including the zero-filled .bss tail
 */

#include "rudyos.h"
#include "ramfs.h"
#include "paging.h"
#include "proc.h"

#define ELF_MAX_PHNUM    32   /* program headers we will scan (any p_type) */
#define ELF_MAX_SEGMENTS 8    /* PT_LOAD segments staged into the image */

/* ELF64 file header (only the fields used below; e_ident handled separately). */
typedef struct {
    u8  e_ident[16];
    u16 e_type;
    u16 e_machine;
    u32 e_version;
    u64 e_entry;
    u64 e_phoff;
    u64 e_shoff;
    u32 e_flags;
    u16 e_ehsize;
    u16 e_phentsize;
    u16 e_phnum;
    u16 e_shentsize;
    u16 e_shnum;
    u16 e_shstrndx;
} __attribute__((packed)) Elf64_Ehdr;

/* ELF64 program header. */
typedef struct {
    u32 p_type;
    u32 p_flags;
    u64 p_offset;
    u64 p_vaddr;
    u64 p_paddr;
    u64 p_filesz;
    u64 p_memsz;
    u64 p_align;
} __attribute__((packed)) Elf64_Phdr;

typedef struct {
    u64 vaddr;
    u64 file_off;
    u64 filesz;
    u64 memsz;
} ElfSegment;

typedef struct {
    u64        entry;
    u64        phoff;       /* e_phoff: needed to locate AT_PHDR */
    u32        phnum;       /* e_phnum: AT_PHNUM */
    u32        phentsize;   /* e_phentsize: AT_PHENT */
    u32        nsegments;
    ElfSegment segments[ELF_MAX_SEGMENTS];
} ElfImage;

/* ELF constants we validate against (values from the System V gABI). */
#define ET_EXEC_          2u
#define EM_X86_64_       62u
#define PT_LOAD_          1u
#define ELFCLASS64_       2u
#define ELFDATA2LSB_      1u
#define EV_CURRENT_       1u
#define EI_CLASS_OFFSET   4u
#define EI_DATA_OFFSET    5u
#define EI_VERSION_OFFSET 6u

/* 2 MiB page tables built by boot/stage2.S: four PDs of 512 entries at
 * 0x3000..0x6FFF, PML4[0] -> PDPT[0..3] -> PD0..PD3. */
#define PT_PD_BASE    0x3000ULL
#define PT_PAGE_SIZE  0x200000ULL
#define PT_PD_ENTRIES 512ULL
#define PT_PAGE_END   0x100000000ULL   /* identity map covers the first 4 GiB */
#define PT_FLAG_USER  0x4ULL           /* U/S bit in a page table entry */

/* Entry/exit handoff between elf_exec() and the int 0x80 SYS_EXIT handler. */
u64          g_user_kernel_rsp;
u64          g_user_kernel_rip;
volatile u64 g_user_exit_code;

/* Defined in kernel/user.S; not part of the public kernel header.
 *
 * Deliberately NOT declared noreturn: GCC otherwise proves that the code after
 * the call is unreachable and deletes the `resume:` block (the jump back is an
 * assembly `jmp` inside user_return, invisible to the compiler), leaving
 * g_user_kernel_rip pointing at unrelated code. Treating the call as returning
 * keeps the resume block as a reachable fallthrough; at runtime enter_user
 * iretq's and never comes back. */
void enter_user(u64 entry, u64 user_rsp);

/* ---------------------------------------------------------------- helpers */

static void pt_tlb_flush(void)
{
    u64 cr3;
    __asm__ volatile ("mov %%cr3, %0" : "=r"(cr3));
    __asm__ volatile ("mov %0, %%cr3" : : "r"(cr3) : "memory");
}

/* Read the caller's stack pointer. always_inline: the value must be the RSP
 * inside elf_exec(), not some helper's frame. */
static __inline__ __attribute__((always_inline)) u64 read_rsp(void)
{
    u64 rsp;
    __asm__ volatile ("mov %%rsp, %0" : "=r"(rsp));
    return rsp;
}

/* ------------------------------------------------------------- user_map */

/* Set or clear the user/supervisor bit on every 2 MiB page covering
 * [addr, addr + size). All paging levels must permit user access, so the
 * PML4[0] and the relevant PDPT entry get U/S=1 when granting access; the
 * per-page PD bit still decides exactly which pages ring 3 may touch.
 * Pages below USER_BASE are skipped when granting user access so kernel
 * memory can never be exposed to ring 3. */
int user_map(u64 addr, u64 size, int user)
{
    u64 first, end, page;

    if (size == 0) return 0;
    if (addr + size < addr) return -1;          /* wrap-around */
    end = addr + size;
    if (end > PT_PAGE_END) return -1;           /* outside the identity map */

    first = addr & ~(PT_PAGE_SIZE - 1);
    for (page = first; page < end; page += PT_PAGE_SIZE) {
        u64 pd = page >> 21;                    /* 2 MiB page index */
        u64 pdpt_idx = pd / PT_PD_ENTRIES;
        volatile u64 *pdpt = (volatile u64 *)(usize)(0x2000ULL + pdpt_idx * 8ULL);
        volatile u64 *entry = (volatile u64 *)(usize)
            (PT_PD_BASE + pdpt_idx * 0x1000ULL +
             (pd % PT_PD_ENTRIES) * 8ULL);

        if (user && page < USER_BASE) continue;
        if (user) {
            *(volatile u64 *)(usize)0x1000ULL |= PT_FLAG_USER;  /* PML4[0] */
            *pdpt |= PT_FLAG_USER;
            *entry |= PT_FLAG_USER;
        } else {
            *entry &= ~PT_FLAG_USER;
        }
    }

    pt_tlb_flush();
    return 0;
}

/* --------------------------------------------------------------- parser */

/* Validate an ELF64 ET_EXEC/EM_X86_64 image and collect its PT_LOAD segments.
 * e_phnum counts every program header (busybox has 9: 4 PT_LOAD plus NOTE /
 * GNU_* entries); only PT_LOAD segments are staged, at most ELF_MAX_SEGMENTS.
 * Returns 0 and fills *out on success, -1 on any malformed or out-of-range
 * header. Pure: touches only the supplied blob and output buffer. */
int elf_image_from_blob(const u8 *blob, u32 len, ElfImage *out)
{
    Elf64_Ehdr eh;
    u32 i, nph;

    if (!blob || !out) return -1;
    if (len < sizeof(Elf64_Ehdr)) return -1;
    memcpy(&eh, blob, sizeof(eh));

    if (memcmp(eh.e_ident, "\177ELF", 4) != 0) return -1;
    if (eh.e_ident[EI_CLASS_OFFSET] != ELFCLASS64_) return -1;
    if (eh.e_ident[EI_DATA_OFFSET] != ELFDATA2LSB_) return -1;
    if (eh.e_ident[EI_VERSION_OFFSET] != EV_CURRENT_) return -1;

    if (eh.e_type != ET_EXEC_) return -1;
    if (eh.e_machine != EM_X86_64_) return -1;
    if (eh.e_version != EV_CURRENT_) return -1;
    if (eh.e_ehsize != sizeof(Elf64_Ehdr)) return -1;
    if (eh.e_phentsize != sizeof(Elf64_Phdr)) return -1;

    nph = eh.e_phnum;
    if (nph == 0 || nph > ELF_MAX_PHNUM) return -1;

    /* Program header table must lie entirely inside the blob. */
    if (eh.e_phoff > (u64)len) return -1;
    if ((u64)nph * sizeof(Elf64_Phdr) > (u64)len - eh.e_phoff) return -1;

    if (eh.e_entry < USER_BASE || eh.e_entry >= USER_IMAGE_LIMIT) return -1;

    memset(out, 0, sizeof(*out));
    out->entry     = eh.e_entry;
    out->phoff     = eh.e_phoff;
    out->phnum     = nph;
    out->phentsize = eh.e_phentsize;

    for (i = 0; i < nph; i++) {
        Elf64_Phdr ph;
        ElfSegment *seg;

        memcpy(&ph, blob + (usize)(eh.e_phoff + (u64)i * sizeof(ph)),
               sizeof(ph));
        if (ph.p_type != PT_LOAD_) continue;
        if (out->nsegments >= ELF_MAX_SEGMENTS) return -1;

        if (ph.p_filesz > ph.p_memsz) return -1;
        if (ph.p_vaddr < USER_BASE || ph.p_vaddr >= USER_IMAGE_LIMIT) return -1;
        if (ph.p_memsz > USER_IMAGE_LIMIT - ph.p_vaddr) return -1;  /* end in range */
        if (ph.p_offset > (u64)len) return -1;
        if (ph.p_filesz > (u64)len - ph.p_offset) return -1;

        seg = &out->segments[out->nsegments++];
        seg->vaddr    = ph.p_vaddr;
        seg->file_off = ph.p_offset;
        seg->filesz   = ph.p_filesz;
        seg->memsz    = ph.p_memsz;
    }

    if (out->nsegments == 0) return -1;

    /* The entry point must be backed by one of the loaded segments. */
    {
        int found = 0;
        for (i = 0; i < out->nsegments; i++) {
            const ElfSegment *seg = &out->segments[i];
            if (out->entry >= seg->vaddr &&
                out->entry < seg->vaddr + seg->memsz) {
                found = 1;
                break;
            }
        }
        if (!found) return -1;
    }

    return 0;
}

/* -------------------------------------------------------------- loading */

/* v0.4: segments are mapped into the process's own page space by
 * elf_load_space() below; the legacy identity-map loader is gone. */

/* ------------------------------------------------------------- user stack */

/* Linux auxiliary vector tags passed to the new process. */
#define AT_NULL_   0u
#define AT_PHDR_   3u
#define AT_PHENT_  4u
#define AT_PHNUM_  5u
#define AT_PAGESZ_ 6u
#define AT_ENTRY_  9u

#define ELF_PAGE_SIZE 4096u
#define ELF_MAX_ARGC  16

/* Everything the stack builder needs from the parsed image. */
typedef struct {
    u64 entry;       /* AT_ENTRY: runtime entry address */
    u64 phdr_addr;   /* AT_PHDR: mapped program headers, 0 when not mapped */
    u32 phnum;       /* AT_PHNUM */
    u32 phentsize;   /* AT_PHENT */
} ElfStackInfo;

/* Stack memory sink. The kernel writes straight into the identity-mapped user
 * stack; the host test supplies a buffer-backed writer so it can assert the
 * exact qword layout of the initial stack. */
typedef void (*ElfStackWriter)(void *ctx, u64 addr, const void *src, u32 len);

/* Address at which the program header table is mapped, or 0 when no PT_LOAD
 * segment copies those file bytes into the image. The table is only visible to
 * the process when the segment that maps it covers e_phoff; a plain
 * `ld -Ttext=0x400000` or `ld -N` layout usually leaves the headers outside
 * every LOAD, so AT_PHDR/AT_PHENT/AT_PHNUM are then omitted. */
static u64 elf_phdr_vaddr(const ElfImage *img)
{
    u64 bytes;
    u32 i;

    if (img->phentsize != sizeof(Elf64_Phdr)) return 0;
    bytes = (u64)img->phnum * (u64)img->phentsize;
    if (bytes == 0) return 0;

    for (i = 0; i < img->nsegments; i++) {
        const ElfSegment *seg = &img->segments[i];
        u64 va;

        if (img->phoff < seg->file_off) continue;
        if (img->phoff + bytes > seg->file_off + seg->filesz) continue;
        va = seg->vaddr + (img->phoff - seg->file_off);
        if (va < USER_BASE) continue;
        if (va + bytes > USER_IMAGE_LIMIT) continue;
        return va;
    }
    return 0;
}

static void stack_push(ElfStackWriter write, void *ctx, u64 *sp, u64 value)
{
    *sp -= 8;
    write(ctx, *sp, &value, 8);
}

/* Build the SysV initial stack described at the top of this file. Returns the
 * initial RSP (address of argc) or 0 when the argument strings do not fit.
 *
 * Layout, lowest address first:
 *   argc, argv[0..argc-1], NULL, NULL(envp),
 *   auxv pairs, AT_NULL pair, [pad]
 * The qword count is forced even by the pad so argc stays 16-byte aligned. */
static u64 build_user_stack(const ElfStackInfo *info,
                            const char *const argv[], int argc,
                            u64 stack_top,
                            ElfStackWriter write, void *ctx)
{
    u64 sp = stack_top & ~(u64)15;
    u64 argp[ELF_MAX_ARGC];
    u64 tags[5], vals[5];
    u64 qwords;
    usize used = 0;
    u32 naux = 0;
    int i;

    /* 1) copy the argv strings just below the stack top. */
    for (i = 0; i < argc; i++) {
        usize n = strlen(argv[i]) + 1;
        if (n > USER_STACK_SIZE / 2) return 0;
        used += n;
        if (used > USER_STACK_SIZE / 2) return 0;
        sp -= (u64)n;
        write(ctx, sp, argv[i], (u32)n);
        argp[i] = sp;
    }
    sp &= ~(u64)15;

    /* 2) auxiliary vector, in the order it will appear in memory. */
    tags[naux] = AT_PAGESZ_; vals[naux] = (u64)ELF_PAGE_SIZE; naux++;
    tags[naux] = AT_ENTRY_;  vals[naux] = info->entry;        naux++;
    if (info->phdr_addr != 0) {
        tags[naux] = AT_PHDR_;  vals[naux] = info->phdr_addr;    naux++;
        tags[naux] = AT_PHENT_; vals[naux] = (u64)info->phentsize; naux++;
        tags[naux] = AT_PHNUM_; vals[naux] = (u64)info->phnum;   naux++;
    }

    /* argc + argv[argc] + envp[0] + argc word + 2*(naux+1) auxv qwords */
    qwords = 2ULL * (u64)naux + (u64)argc + 5ULL;
    if (qwords & 1ULL) stack_push(write, ctx, &sp, 0);  /* keep RSP aligned */

    /* 3) push from the highest address down. */
    stack_push(write, ctx, &sp, 0);        /* AT_NULL value */
    stack_push(write, ctx, &sp, 0);        /* AT_NULL tag */
    for (i = (int)naux - 1; i >= 0; i--) {
        stack_push(write, ctx, &sp, vals[i]);
        stack_push(write, ctx, &sp, tags[i]);
    }
    stack_push(write, ctx, &sp, 0);        /* envp[0] = NULL */
    stack_push(write, ctx, &sp, 0);        /* argv[argc] = NULL */
    for (i = argc - 1; i >= 0; i--)
        stack_push(write, ctx, &sp, argp[i]);
    stack_push(write, ctx, &sp, (u64)argc);
    return sp;
}

/* ------------------------------------------------------- v0.4 page spaces */

/* Stack writer that goes through the page tables of a private address space.
 * ctx points at the cr3 value. */
static void space_stack_write(void *ctx, u64 addr, const void *src, u32 len)
{
    u64 cr3 = *(const u64 *)ctx;
    u64 phys = paging_translate(cr3, addr);
    if (phys == 0 || len == 0) return;
    memcpy((void *)(usize)phys, src, (usize)len);
}

/* Ensure every 2 MiB page covering [vaddr, vaddr+len) is mapped in cr3,
 * allocating zeroed frames as needed and recording them for the reaper. */
static int space_touch_range(u64 cr3, u64 vaddr, u64 len,
                             u64 *frames, int max_frames, int *nframes)
{
    u64 start, end, va;
    if (len == 0) return 0;
    start = vaddr & ~(PAGING_2M - 1);
    end = (vaddr + len + PAGING_2M - 1) & ~(PAGING_2M - 1);
    for (va = start; va < end; va += PAGING_2M) {
        u64 phys;
        if (paging_is_user(cr3, va)) continue;
        phys = paging_alloc_2m();
        if (phys == 0) return -1;
        memset(paging_map_phys(phys), 0, (usize)PAGING_2M);
        if (paging_map_2m(cr3, va, phys, 1) != 0) {
            paging_free_2m(phys);
            return -1;
        }
        if (frames != NULL && nframes != NULL && *nframes < max_frames) {
            frames[*nframes] = phys;
            *nframes += 1;
        }
    }
    return 0;
}

/* Copy bytes into a space, splitting at 2 MiB page boundaries. */
static int space_write(u64 cr3, u64 vaddr, const void *src, u64 len)
{
    const u8 *p = (const u8 *)src;
    u64 off = 0;
    while (off < len) {
        u64 va = vaddr + off;
        u64 phys = paging_translate(cr3, va);
        u64 page_left = PAGING_2M - (va & (PAGING_2M - 1));
        u64 chunk = len - off;
        if (phys == 0) return -1;
        if (chunk > page_left) chunk = page_left;
        memcpy(paging_map_phys(phys), p + off, (usize)chunk);
        off += chunk;
    }
    return 0;
}

int elf_load_space(const u8 *blob, u32 len, u64 cr3,
                   const char *const argv[], int argc,
                   u64 *frames, int max_frames, int *nframes,
                   u64 *entry_out, u64 *rsp_out, u64 *image_end_out)
{
    ElfImage img;
    ElfStackInfo info;
    u64 user_rsp;
    u32 i;

    if (!blob || !entry_out || !rsp_out) return -1;
    if (argc < 0 || argc > ELF_MAX_ARGC) return -1;
    if (elf_image_from_blob(blob, len, &img) != 0) return -1;

    for (i = 0; i < img.nsegments; i++) {
        const ElfSegment *seg = &img.segments[i];
        if (space_touch_range(cr3, seg->vaddr, seg->memsz,
                              frames, max_frames, nframes) != 0) {
            return -1;
        }
        if (seg->filesz != 0 &&
            space_write(cr3, seg->vaddr, blob + (usize)seg->file_off,
                        seg->filesz) != 0) {
            return -1;
        }
        if (seg->memsz > seg->filesz) {
            /* bss tail: frames are already zeroed by space_touch_range */
        }
    }

    /* One 2 MiB page holds the whole 256 KiB user stack. The page that
     * CONTAINS USER_STACK_TOP is the right one: the stack grows down from
     * 0x07F00000, so 0x07E00000..0x08000000. */
    {
        u64 stack_page = USER_STACK_TOP & ~(PAGING_2M - 1);
        u64 stack_phys;
        if (space_touch_range(cr3, stack_page, PAGING_2M,
                              frames, max_frames, nframes) != 0) {
            return -1;
        }
        stack_phys = paging_translate(cr3, stack_page);
        if (stack_phys == 0) return -1;
        memset(paging_map_phys(stack_phys & ~(PAGING_2M - 1)), 0, (usize)PAGING_2M);
    }

    info.entry = img.entry;
    info.phdr_addr = elf_phdr_vaddr(&img);
    info.phnum = img.phnum;
    info.phentsize = img.phentsize;
    user_rsp = build_user_stack(&info, argv, argc, USER_STACK_TOP,
                                space_stack_write, (void *)&cr3);
    if (user_rsp == 0) return -1;

    if (image_end_out != NULL) {
        u64 end = 0;
        u32 k;
        for (k = 0; k < img.nsegments; k++) {
            u64 e = img.segments[k].vaddr + img.segments[k].memsz;
            if (e > end) end = e;
        }
        *image_end_out = end;
    }
    *entry_out = img.entry;
    *rsp_out = user_rsp;
    return 0;
}

/* ------------------------------------------------------------- elf_exec */

/* Run a static ELF64 executable with a caller-supplied argv.
 * v0.4: every exec creates a real process with its own address space; the
 * caller blocks in proc_wait() until that process exits. */
int elf_exec_argv(const char *path, const char *const argv[], int argc)
{
    int pid, i;

    if (!path) return -1;
    if (argc < 0 || argc > ELF_MAX_ARGC) return -1;
    if (argc > 0 && !argv) return -1;
    for (i = 0; i < argc; i++)
        if (!argv[i]) return -1;

    pid = proc_exec(path, argv, argc);
    if (pid < 0) return -1;
    return proc_wait(pid);
}

/* Default entry point: argv[0] = "(app)", argc = 1. */
int elf_exec(const char *path)
{
    static const char *const app_argv[2] = { "(app)", NULL };
    return elf_exec_argv(path, app_argv, 1);
}

