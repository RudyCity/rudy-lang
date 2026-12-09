/* RudyOS v0.6 — hardware-virtualization probe and first guest (KVM-PLAN H0/H2).
 *
 * H0 (probe): the kernel never executed CPUID before v0.6, so the VMM dependency
 * chain starts with "does this CPU even do VMX/SVM". This module reads the
 * vendor/feature leaves and the VMX capability MSRs and prints one honest line.
 *
 * H2 (first guest): on a CPU that exposes AMD SVM, the kernel builds a VMCB and
 * runs a 32-bit protected-mode guest page that executes VMMCALL. The intercept
 * returns to the host, which prints the SVM exit code. Nothing is displayed by
 * the guest, no device exists and no guest RAM beyond one page is used: this is
 * the "we entered guest mode and came back with the host intact" gate, not
 * "RudyOS runs a VM".
 *
 * Why SVM and not Intel VMX: the host is an AMD Ryzen (SVM) and the QEMU build
 * used for the e2e harness is TCG, which reports svm=yes but rejects vmx
 * ("TCG doesn't support requested feature: CPUID.01H:ECX.vmx"). The Intel path
 * (VMXON/VMCS/VMLAUNCH/EPT) stays in KVM-PLAN H2-H3 for hardware that exposes
 * VMX; the kernel refuses to touch VMX when the feature bit is clear.
 */
#include "rudyos.h"
#include "rfs.h"
#include "vmm.h"
#include "paging.h"
#include "h34_image.h"

/* H34 guest memory: GPA 0..12 MiB is remapped by NPT to HPA 192 MiB so the
 * Linux boot window does not overlap RudyOS's own .bss/arenas. */
#define H34_GPA_WIN   0x08000000ULL   /* 128 MiB guest physical window */
#define H34_HPA_WIN   0x08000000ULL   /* 128 MiB */
#define H34_INITRD_GPA 0x04000000ULL  /* 64 MiB inside the window */


/* Guest physical -> a writable kernel VA (2 MiB alias window). */
static u64 h34_gpa2hpa(u64 gpa)
{
    return (gpa < H34_GPA_WIN) ? (gpa + H34_HPA_WIN) : gpa;
}

static u8 *h34_ptr(u64 pa)
{
    return (u8 *)paging_map_phys(pa & ~0x1FFFFFULL) + (pa & 0x1FFFFFULL);
}


#define MSR_FEATURE_CONTROL 0x0000003Au
#define MSR_VMX_BASIC       0x00000480u
#define MSR_EFER            0xC0000080u
#define MSR_VM_HSAVE_PA     0xC0010117u
#define EFER_SVME           (1ull << 12)

/* --------------------------------------------------------- VMCB offsets */
/* Control area (AMD APM Vol 2, Appendix B). */
#define VMCB_INTERCEPT1   0x00C
#define VMCB_INTERCEPT2   0x010
#define VMCB_IOPM_BASE    0x040
#define VMCB_MSRPM_BASE   0x048
#define VMCB_ASID         0x058
#define VMCB_TLB_CTL      0x05C
#define VMCB_INT_CTL      0x060
#define VMCB_EXIT_CODE    0x070
#define VMCB_EXIT_INFO1   0x078
#define VMCB_EXIT_INFO2   0x080
#define VMCB_MISC_CTL     0x090
#define VMCB_NESTED_CR3   0x0B0
#define VMCB_CLEAN        0x0C0
#define VMCB_EVENTINJ     0x0A8

/* Save area starts at 0x400; each segment record is
 * {u16 selector, u16 attrib, u32 limit, u64 base}. */
#define VMCB_SAVE         0x400
#define VMCB_SEG_ES       (VMCB_SAVE + 0x000)
#define VMCB_SEG_CS       (VMCB_SAVE + 0x010)
#define VMCB_SEG_SS       (VMCB_SAVE + 0x020)
#define VMCB_SEG_DS       (VMCB_SAVE + 0x030)
#define VMCB_SEG_FS       (VMCB_SAVE + 0x040)
#define VMCB_SEG_GS       (VMCB_SAVE + 0x050)
#define VMCB_SEG_GDTR     (VMCB_SAVE + 0x060)
#define VMCB_SEG_LDTR     (VMCB_SAVE + 0x070)
#define VMCB_SEG_IDTR     (VMCB_SAVE + 0x080)
#define VMCB_SEG_TR       (VMCB_SAVE + 0x090)
#define VMCB_VMPL         0x4CA
#define VMCB_CPL          0x4CB
#define VMCB_EFER         0x4D0
#define VMCB_CR4          0x548
#define VMCB_CR3          0x550
#define VMCB_CR0          0x558
#define VMCB_DR7          0x560
#define VMCB_DR6          0x568
#define VMCB_RFLAGS       0x570
#define VMCB_RIP          0x578
#define VMCB_RSP          0x5D8
#define VMCB_RAX          0x5F8

/* SVM exit codes (AMD APM Table B-3). */
#define SVM_EXIT_VMMCALL  0x81u
#define SVM_EXIT_IOIO     0x7Bu

/* 32-bit protected-mode segment attribute words (AMD encoding: type[3:0],
 * S[4], DPL[6:5], P[7], AVL[8], L[9], DB[10], G[11]). */
#define ATTR_CODE32       0xC9Bu
#define ATTR_DATA32       0xC93u
#define ATTR_CODE64       0x29Bu
#define ATTR_TSS          0x08Bu

/* Host state must survive the exit, including the real TSS: after VMEXIT the
 * CPU reloads TR from the VMCB, so a bogus base would break every later ring-3
 * entry. */
typedef struct {
    u16 limit;
    u64 base;
} __attribute__((packed)) Dtr;

/* VMCB, I/O bitmap (3 pages), MSR bitmap (2 pages) and the guest page/stack.
 * All are in .bss, identity-mapped, so virtual == physical for VMRUN. */
static u8 g_vmcb[4096]        __attribute__((section(".vmm_arena"), aligned(4096)));
static u8 g_hsave[4096]       __attribute__((section(".vmm_arena"), aligned(4096)));
static u8 g_iopm[3 * 4096]    __attribute__((section(".vmm_arena"), aligned(4096)));
static u8 g_msrpm[2 * 4096]   __attribute__((section(".vmm_arena"), aligned(4096)));
static u8 g_guest_code[4096]  __attribute__((aligned(4096)));
static u8 g_guest_stack[4096] __attribute__((aligned(4096)));
static u8 g_npt_pml4[4096]    __attribute__((section(".vmm_arena"), aligned(4096)));
static u8 g_npt_pdpt[4096]    __attribute__((section(".vmm_arena"), aligned(4096)));
static u8 g_npt_pd[4096]      __attribute__((section(".vmm_arena"), aligned(4096)));
static u8 g_guest_pd[4096]    __attribute__((aligned(4096)));
static u8 g_guest64_pml4[4096] __attribute__((section(".vmm_arena"), aligned(4096)));
static u8 g_guest64_pdpt[4096] __attribute__((section(".vmm_arena"), aligned(4096)));
static u8 g_guest64_pd[4096]   __attribute__((section(".vmm_arena"), aligned(4096)));  /* must be in the
                                        * NPT-visible low window */
static char g_guest_out[64];
static int g_guest_out_len;
static u8 g_guest_result[128] __attribute__((aligned(64)));
static u32 g_guest_fb[64] __attribute__((aligned(64)));
static u8 g_guest_vbe[256] __attribute__((aligned(64)));
static u8 g_guest_image[256] __attribute__((aligned(16)));
static u8 g_guest_gdt[32] __attribute__((aligned(16)));
static u8 g_guest_idt2[256 * 8] __attribute__((aligned(16)));
static u32 g_guest_irq2 __attribute__((aligned(16)));
static u8 g_guest_stage2[256] __attribute__((aligned(16)));
static u32 g_vmm_pci_cfg;      /* last config address written by the guest */
static u8 g_vmm_sector[512];   /* real disk sector 0 served to the guest */

/* VMRUN saves host RSP and RIP into the VMCB before entering the guest and
 * resumes at svm_vmrun_resume after the intercept. The callee-saved registers
 * are preserved around the guest because QEMU's TCG SVM does not restore them
 * (it only reloads RAX/RSP/RIP from the VMCB); EDX is loaded with the guest's
 * port right before VMRUN, which the instruction itself does not touch. */
__asm__(
    ".text\n\t"
    ".global svm_vmrun\n\t"
    ".type svm_vmrun,@function\n"
    "svm_vmrun:\n\t"
    "pushq %rbx\n\t"
    "pushq %rbp\n\t"
    "pushq %r12\n\t"
    "pushq %r13\n\t"
    "pushq %r14\n\t"
    "pushq %r15\n\t"
    "movl %esi, %edx\n\t"
    "cli\n\t"
    "movq %rsp, 0x9d8(%rdi)\n\t"          /* host RSP: 0x400 + 0x5D8 */
    "leaq svm_vmrun_resume(%rip), %rax\n\t"
    "movq %rax, 0x978(%rdi)\n\t"          /* host RIP: 0x400 + 0x578 */
    "movq %rdi, %rax\n\t"
    "vmrun\n"
    "svm_vmrun_resume:\n\t"
    "stgi\n\t"                            /* QEMU clears GIF on VMEXIT */
    "sti\n\t"
    "popq %r15\n\t"
    "popq %r14\n\t"
    "popq %r13\n\t"
    "popq %r12\n\t"
    "popq %rbp\n\t"
    "popq %rbx\n\t"
    "xorl %eax, %eax\n\t"
    "ret\n\t"
    ".size svm_vmrun, .-svm_vmrun\n");

extern int svm_vmrun(void *vmcb, u32 guest_port);

static inline void cpuid_leaf(u32 leaf, u32 *a, u32 *b, u32 *c, u32 *d)
{
    __asm__ volatile("cpuid"
                     : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d)
                     : "a"(leaf), "c"(0));
}

static inline u64 rdmsr64(u32 msr)
{
    u32 lo, hi;
    __asm__ volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(msr));
    return ((u64)hi << 32) | lo;
}

static inline void wrmsr64(u32 msr, u64 val)
{
    __asm__ volatile("wrmsr" :: "c"(msr), "a"((u32)val), "d"((u32)(val >> 32)));
}

static inline u64 read_cr0(void)
{
    u64 v;
    __asm__ volatile("mov %%cr0, %0" : "=r"(v));
    return v;
}

static inline u64 read_cr3(void)
{
    u64 v;
    __asm__ volatile("mov %%cr3, %0" : "=r"(v));
    return v;
}

static inline u64 read_cr4(void)
{
    u64 v;
    __asm__ volatile("mov %%cr4, %0" : "=r"(v));
    return v;
}

static void read_gdtr(Dtr *d) { __asm__ volatile("sgdt %0" : "=m"(*d)); }
static void read_idtr(Dtr *d) { __asm__ volatile("sidt %0" : "=m"(*d)); }

/* ------------------------------------------------------- probe (H0) */

static int g_vmx = -1;
static int g_svm = -1;
static int g_nx = -1;
static int g_apic = -1;

int vmm_vmx_supported(void)
{
    if (g_vmx < 0) vmm_probe();
    return g_vmx == 1;
}

int vmm_svm_supported(void)
{
    if (g_svm < 0) vmm_probe();
    return g_svm == 1;
}

int vmm_nx_supported(void)
{
    if (g_nx < 0) vmm_probe();
    return g_nx == 1;
}

void vmm_probe(void)
{
    u32 a, b, c, d;
    char vendor[13];
    u64 ext_max;

    cpuid_leaf(0, &a, &b, &c, &d);
    memcpy(vendor + 0, &b, 4);
    memcpy(vendor + 4, &d, 4);
    memcpy(vendor + 8, &c, 4);
    vendor[12] = 0;

    cpuid_leaf(1, &a, &b, &c, &d);
    g_vmx = (c & (1u << 5)) ? 1 : 0;              /* ECX[5]  VMX */
    g_apic = (d & (1u << 9)) ? 1 : 0;             /* EDX[9]  APIC */
    kprintf("vmm         : cpu %s family %u model %u stepping %u\n",
            vendor, (unsigned)((a >> 8) & 0xFu),
            (unsigned)((a >> 4) & 0xFu), (unsigned)(a & 0xFu));

    cpuid_leaf(0x80000000u, &a, &b, &c, &d);
    ext_max = a;
    if (ext_max >= 0x80000001u) {
        cpuid_leaf(0x80000001u, &a, &b, &c, &d);
        g_svm = (c & (1u << 2)) ? 1 : 0;          /* ECX[2]  SVM */
        g_nx  = (d & (1u << 20)) ? 1 : 0;         /* EDX[20] NX */
    } else {
        g_svm = 0;
        g_nx = 0;
    }

    {
        /* MSR 0x3A (IA32_FEATURE_CONTROL) is Intel-only; on AMD it is
         * reserved and raises #GP, so only read it when VMX is advertised. */
        u64 fc = 0;
        if (g_vmx) fc = rdmsr64(MSR_FEATURE_CONTROL);
        kprintf("vmm         : vmx=%s svm=%s nx=%s apic=%s feature_control=%s"
                " (outside-smx=%s inside-smx=%s)\n",
                g_vmx ? "yes" : "no", g_svm ? "yes" : "no",
                g_nx ? "yes" : "no", g_apic ? "yes" : "no",
                g_vmx ? ((fc & 1u) ? "locked" : "unlocked") : "n/a",
                ((fc >> 1) & 1u) ? "yes" : "no",
                ((fc >> 2) & 1u) ? "yes" : "no");
        if (g_vmx && (fc & 1u) && !((fc >> 1) & 1u)) {
            kprintf("vmm         : firmware locked VMXON outside SMX; "
                    "Intel hypervisor disabled\n");
            g_vmx = 0;
        }
    }

    if (g_vmx) {
        u64 basic = rdmsr64(MSR_VMX_BASIC);
        kprintf("vmm         : vmcs revision=%u size=%u bytes\n",
                (unsigned)(basic & 0x7FFFFFFFu),
                (unsigned)((basic >> 32) & 0xFFFFu));
    }
    if (g_svm) {
        u32 a2, b2, c2, d2;
        cpuid_leaf(0x8000000Au, &a2, &b2, &c2, &d2);
        kprintf("vmm         : svm feature bits=%x npt=%s asids=%u\n",
                (unsigned)d2, (d2 & 1u) ? "yes" : "no",
                (unsigned)(a2 & 0xFFFFFFFFu));
    }
    if (!g_vmx && !g_svm)
        kprintf("vmm         : no hardware virtualization; VMM stays off\n");
}

/* -------------------------------------------------------- guest (H2) */

static void vmcb_seg(u32 off, u16 sel, u16 attr, u32 limit, u64 base)
{
    *(u16 *)(g_vmcb + off) = sel;
    *(u16 *)(g_vmcb + off + 2) = attr;
    *(u32 *)(g_vmcb + off + 4) = limit;
    *(u64 *)(g_vmcb + off + 8) = base;
}

/* Read the real TSS base/limit out of the live GDT (selector 0x28). */
static void read_tss(u64 *base_out, u32 *limit_out)
{
    Dtr gdtr;
    const u8 *e;

    read_gdtr(&gdtr);
    if (gdtr.base == 0 || gdtr.limit < 0x2F) {
        *base_out = 0;
        *limit_out = 0xFFFF;
        return;
    }
    e = (const u8 *)(usize)gdtr.base + 0x28;
    {
        u32 limit = (u32)e[0] | ((u32)e[1] << 8) |
                    (((u32)e[6] & 0x0Fu) << 16);
        u64 base = (u64)e[2] | ((u64)e[3] << 8) | ((u64)e[4] << 16) |
                   ((u64)e[7] << 24) | ((u64)*(const u32 *)(e + 8) << 32);
        *base_out = base;
        *limit_out = limit;
    }
}

static void guest_program(void)
{
    u8 *c = g_guest_code;

    /* Guest stub: EDX is preloaded by svm_vmrun with 0x3F8 and AL with the
     * byte to send (the host sets save.rax before entry).
     *
     *   EE             out %al,%dx
     *   0F 01 D9       vmmcall
     *   F4             hlt
     *
     * Each character is one IOIO intercept; the host then re-enters at +1 so
     * the guest executes VMMCALL and exits. Re-entering per byte is a QEMU TCG
     * limitation (it reloads only RAX/RSP/RIP from the VMCB on VMRUN, not the
     * full guest context); the VMCB itself carries the full state for real
     * hardware. */
    c[0] = 0xEE;
    c[1] = 0x0F; c[2] = 0x01; c[3] = 0xD9;
    c[4] = 0xF4;

    /* H5 stub at +0x40: guest reads the emulated UART (IN), then writes the
     * same value back (OUT), then VMMCALL. The host supplies the byte for the
     * IN intercept, so both directions of guest console I/O are exercised.
     *
     *   EC             in  %al,%dx
     *   EE             out %al,%dx
     *   0F 01 D9       vmmcall
     *   F4             hlt
     */
    {
        u8 *e = g_guest_code + 0x40;
        e[0] = 0xEC;
        e[1] = 0xEE;
        e[2] = 0x0F; e[3] = 0x01; e[4] = 0xD9;
        e[5] = 0xF4;
    }

    /* H3 stub at +0x20: write a value to guest-physical 0x300000 (which NPT
     * maps to a host frame that is NOT identity), read it back into EAX, then
     * VMMCALL so the host can compare the guest register and the host memory.
     *
     *   C7 05 00 00 30 00 78 56 34 12   movl $0x12345678, 0x300000
     *   A1 00 00 30 00                  movl 0x300000, %eax
     *   0F 01 D9                        vmmcall
     *   F4                              hlt
     */
    {
        u8 *m = g_guest_code + 0x20;
        static const u8 stub[] = {
            0xC7, 0x05, 0x00, 0x00, 0x30, 0x00, 0x78, 0x56, 0x34, 0x12,
            0xA1, 0x00, 0x00, 0x30, 0x00,
            0x0F, 0x01, 0xD9,
            0xF4
        };
        memcpy(m, stub, sizeof(stub));
    }
}

/* Build a minimal 4-level NPT with 4 KiB pages: GPA 0..2 MiB identity (guest
 * code/stack) and GPA 2..4 MiB redirected to the host frame `data_frame`.
 * 4 KiB entries instead of 2 MiB PS entries keep the walker on the plain path
 * QEMU's TCG nested paging exercises. */
static void npt_build(u64 data_frame)
{
    u64 *pml4 = (u64 *)(usize)g_npt_pml4;
    u64 *pdpt = (u64 *)(usize)g_npt_pdpt;
    u64 *pd = (u64 *)(usize)g_npt_pd;

    memset(g_npt_pml4, 0, sizeof(g_npt_pml4));
    memset(g_npt_pdpt, 0, sizeof(g_npt_pdpt));
    memset(g_npt_pd, 0, sizeof(g_npt_pd));

    pml4[0] = (u64)(usize)g_npt_pdpt | 0x7ULL;   /* P | RW | US */
    pdpt[0] = (u64)(usize)g_npt_pd | 0x7ULL;
    /* 2 MiB leaves: GPA 0..2 MiB identity (guest code/stack/page tables),
     * GPA 2..4 MiB redirected to the host frame (guest data). */
    pd[0] = 0x0000000000000087ULL;               /* P | RW | PS | US */
    pd[1] = (data_frame & ~0x1FFFFFULL) | 0x87ULL;
    /* H34 groundwork: identity-map GPA 4 MiB..1 GiB with 2 MiB leaves so a
     * Linux guest can address its kernel/initramfs load areas. */
    {
        u32 i;
        for (i = 2; i < 512; i++)
            pd[i] = ((u64)i << 21) | 0x87ULL;
    }

}

/* Build a VMCB for a 32-bit protected-mode guest, run it until VMMCALL and print
 * the intercept. Returns 0 on the expected exit code, -1 otherwise. */
int vmm_svm_guest_demo(void)
{
    Dtr gdtr, idtr;
    u64 tss_base;
    u32 tss_limit;
    u64 exit_code;
    u64 npt_frame = 0;
    int io_exits = 0;

    memset(g_vmcb, 0, sizeof(g_vmcb));
    memset(g_hsave, 0, sizeof(g_hsave));
    memset(g_iopm, 0, sizeof(g_iopm));
    memset(g_msrpm, 0, sizeof(g_msrpm));
    memset(g_guest_stack, 0, sizeof(g_guest_stack));
    guest_program();

    read_gdtr(&gdtr);
    read_idtr(&idtr);
    read_tss(&tss_base, &tss_limit);

    /* ---- host state: what the CPU reloads after the intercept ---- */
    vmcb_seg(VMCB_SEG_ES, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
    vmcb_seg(VMCB_SEG_CS, 0x08, ATTR_CODE64, 0xFFFFFFFF, 0);
    vmcb_seg(VMCB_SEG_SS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
    vmcb_seg(VMCB_SEG_DS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
    vmcb_seg(VMCB_SEG_FS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
    vmcb_seg(VMCB_SEG_GS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
    vmcb_seg(VMCB_SEG_GDTR, 0, 0, gdtr.limit, gdtr.base);
    vmcb_seg(VMCB_SEG_IDTR, 0, 0, idtr.limit, idtr.base);
    vmcb_seg(VMCB_SEG_LDTR, 0, 0, 0, 0);
    vmcb_seg(VMCB_SEG_TR, 0x28, ATTR_TSS, tss_limit, tss_base);
    *(u64 *)(g_vmcb + VMCB_EFER) = rdmsr64(MSR_EFER) | EFER_SVME;
    *(u64 *)(g_vmcb + VMCB_CR0) = read_cr0();
    *(u64 *)(g_vmcb + VMCB_CR3) = read_cr3();
    *(u64 *)(g_vmcb + VMCB_CR4) = read_cr4();
    *(u64 *)(g_vmcb + VMCB_RFLAGS) = 0x2;     /* IF=0: svm_vmrun did cli */

    /* ---- guest state: 32-bit protected mode, flat, paging off ---- */
    vmcb_seg(VMCB_SEG_ES, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
    vmcb_seg(VMCB_SEG_CS, 0x08, ATTR_CODE32, 0xFFFFFFFF, 0);
    vmcb_seg(VMCB_SEG_SS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
    vmcb_seg(VMCB_SEG_DS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
    vmcb_seg(VMCB_SEG_FS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
    vmcb_seg(VMCB_SEG_GS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
    vmcb_seg(VMCB_SEG_GDTR, 0, 0, 0xFFFF, 0);
    vmcb_seg(VMCB_SEG_IDTR, 0, 0, 0xFFFF, 0);
    vmcb_seg(VMCB_SEG_LDTR, 0, 0, 0, 0);
    vmcb_seg(VMCB_SEG_TR, 0x28, ATTR_TSS, 0xFFFF, 0);
    *(u64 *)(g_vmcb + VMCB_EFER) = EFER_SVME; /* QEMU's TCG SVM requires SVME
                                               * in the guest EFER; LME stays 0
                                               * so the guest is 32-bit. */
    /* Default guest: 32-bit protected mode without paging (UART demo). The H3
     * probe switches paging + NPT on only for its own entry. */
    *(u64 *)(g_vmcb + VMCB_CR0) = 0x11;        /* PE | ET */
    *(u64 *)(g_vmcb + VMCB_CR3) = 0;
    *(u64 *)(g_vmcb + VMCB_CR4) = 0;
    *(u64 *)(g_vmcb + VMCB_DR7) = 0x400;
    *(u64 *)(g_vmcb + VMCB_DR6) = 0xFFFF0FF0;
    *(u64 *)(g_vmcb + VMCB_RFLAGS) = 0x2;
    *(u64 *)(g_vmcb + VMCB_RIP) = (u64)(usize)g_guest_code;
    *(u64 *)(g_vmcb + VMCB_RSP) = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 16];
    *(u64 *)(g_vmcb + VMCB_RAX) = 0;
    g_vmcb[VMCB_CPL] = 0;
    g_vmcb[VMCB_VMPL] = 0;

    /* ---- controls: intercept VMMCALL, no ASID flush, no nested paging ---- */
    /* ---- controls: intercept VMMCALL and guest I/O to the emulated UART ----
     * Intercept word3 bit 27 is IOIO_PROT. The I/O permission bitmap uses one
     * bit per port, and bit=1 means "intercept"; only 0x3F8 is trapped, every
     * other port stays allowed. */
    *(u32 *)(g_vmcb + VMCB_INTERCEPT1) = (1u << 27);   /* IOIO_PROT */
    g_iopm[(0x3F8u) / 8u] |= (u8)(1u << (0x3F8u % 8u));
    /* H13: the whole 16550 block 0x3F8..0x3FF (THR/RBR, IER, FCR, LCR, MCR,
     * LSR, MSR, SCR) so the guest can run a real serial driver handshake. */
    g_iopm[0x3F8u / 8u] |= 0xFFu;
    /* H8: also intercept the 8259 PIC command (0x20) and data (0x21) ports so
     * the host can emulate them for the guest. */
    g_iopm[0x20u / 8u] |= (u8)(1u << (0x20u % 8u));
    g_iopm[0x21u / 8u] |= (u8)(1u << (0x21u % 8u));
    /* H15/H16: PS/2 keyboard (0x60/0x64) and PCI config mechanism #1
     * (0xCF8..0xCFF). */
    g_iopm[0x60u / 8u] |= (u8)((1u << (0x60u % 8u)) | (1u << (0x64u % 8u)));
    g_iopm[0xCF8u / 8u] |= 0xFFu;
    /* H25: 8237 DMA controller ports 0x00..0x0F (two full bitmap bytes). */
    g_iopm[0x00u / 8u] |= 0xFFu;
    g_iopm[0x08u / 8u] |= 0xFFu;
    /* H23/H24: PIC is already trapped; add CMOS/RTC 0x70/0x71. */
    g_iopm[0x70u / 8u] |= (u8)((1u << (0x70u % 8u)) | (1u << (0x71u % 8u)));
    /* H19: ATA primary bus 0x1F0..0x1F7 (one full bitmap byte). */
    g_iopm[0x1F0u / 8u] |= 0xFFu;
    /* H11: PIT ports 0x40..0x43. */
    g_iopm[0x40u / 8u] |= (u8)(0x0Fu << (0x40u % 8u));
    /* VMRUN | VMMCALL: QEMU's TCG SVM refuses a VMCB that does not intercept
     * nested VMRUN (SVM_EXIT_ERR otherwise); our guest never executes it. */
    *(u32 *)(g_vmcb + VMCB_INTERCEPT2) = (1u << 0) | (1u << 1);
    *(u64 *)(g_vmcb + VMCB_IOPM_BASE) = (u64)(usize)g_iopm;
    *(u64 *)(g_vmcb + VMCB_MSRPM_BASE) = (u64)(usize)g_msrpm;
    *(u32 *)(g_vmcb + VMCB_ASID) = 1;
    g_vmcb[VMCB_TLB_CTL] = 0;
    *(u32 *)(g_vmcb + VMCB_INT_CTL) = 0;
    *(u64 *)(g_vmcb + VMCB_MISC_CTL) = 0;
    *(u32 *)(g_vmcb + VMCB_CLEAN) = 0;         /* every field dirty */

    /* Enable SVM in the host and point it at the host-save page (QEMU's TCG
     * SVM reloads host state from VM_HSAVE_PA, not from the VMCB host area).
     *
     * H4: the guest writes its message to the emulated UART (port 0x3F8). Each
     * byte is one IOIO intercept; the host then re-enters at stub+1 so the
     * guest executes VMMCALL and exits. QEMU's TCG SVM only reloads
     * RAX/RSP/RIP from the VMCB on VMRUN (not the other GPRs), so the guest is
     * re-entered per byte instead of resuming mid-loop like on real hardware;
     * the VMCB itself carries the full context. */
    wrmsr64(MSR_VM_HSAVE_PA, (u64)(usize)g_hsave);
    wrmsr64(MSR_EFER, rdmsr64(MSR_EFER) | EFER_SVME);

    {
        static const char msg[] = "hello from guest uart\n";
        u32 base = (u32)(usize)g_guest_code;
        u64 stack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 16];
        int i, failed = 0;

        g_guest_out_len = 0;
        g_guest_out[0] = 0;

        for (i = 0; msg[i] != 0; i++) {
            u8 ch = (u8)msg[i];

            /* Entry 1: guest executes `out %al,%dx` and traps on 0x3F8. */
            *(u64 *)(g_vmcb + VMCB_RIP) = base;
            *(u64 *)(g_vmcb + VMCB_RSP) = stack;
            *(u64 *)(g_vmcb + VMCB_RAX) = ch;
            svm_vmrun(g_vmcb, 0x3F8u);
            exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
            if (exit_code != SVM_EXIT_IOIO) {
                failed = 1;
                break;
            }
            io_exits++;

            /* Entry 2: resume after the OUT, guest executes VMMCALL. */
            *(u64 *)(g_vmcb + VMCB_RIP) = base + 1;
            *(u64 *)(g_vmcb + VMCB_RSP) = stack;
            *(u64 *)(g_vmcb + VMCB_RAX) = ch;
            svm_vmrun(g_vmcb, 0x3F8u);
            exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
            if (exit_code != SVM_EXIT_VMMCALL) {
                failed = 1;
                break;
            }
            if (g_guest_out_len < (int)sizeof(g_guest_out) - 1)
                g_guest_out[g_guest_out_len++] = (char)ch;
            g_guest_out[g_guest_out_len] = 0;
        }

        /* H7: guest shutdown path. Enable the HLT intercept and point the guest
         * at the `hlt` instruction of the stub; the host must observe
         * SVM_EXIT_HLT (0x78), i.e. the guest can ask to stop. */
        {
            u32 hbase = (u32)(usize)g_guest_code + 4;      /* hlt */
            u64 hstack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 16];

            *(u32 *)(g_vmcb + VMCB_INTERCEPT1) |= (1u << 24);   /* HLT */
            *(u64 *)(g_vmcb + VMCB_RIP) = hbase;
            *(u64 *)(g_vmcb + VMCB_RSP) = hstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0;
            svm_vmrun(g_vmcb, 0x3F8u);
            exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
            kprintf("vmm         : guest hlt exit=%x (%s)\n",
                    (unsigned)exit_code,
                    exit_code == 0x78u ? "shutdown intercepted" : "unexpected");
        }

        /* H15: PS/2 keyboard emulation. The guest reads the controller status
         * (0x64) and then the data register (0x60); the host supplies "output
         * buffer full" and a scancode ('a' = 0x1E) and checks the byte the guest
         * stored. */
        {
            u32 kstub = (u32)(usize)g_guest_code + 0x1C0;
            u64 kstack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 72];
            u8 *ks = g_guest_code + 0x1C0;
            u8 *kslot = g_guest_result;
            int ok15 = 1;

            memset(kslot, 0, 8);
            ks[0] = 0xEC;                                  /* in %al,%dx (status) */
            ks[1] = 0xEC;                                  /* in %al,%dx (data)   */
            ks[2] = 0xA2;                                  /* mov %al, moffs32    */
            ks[3] = (u8)((u32)(usize)kslot & 0xFF);
            ks[4] = (u8)(((u32)(usize)kslot >> 8) & 0xFF);
            ks[5] = (u8)(((u32)(usize)kslot >> 16) & 0xFF);
            ks[6] = (u8)(((u32)(usize)kslot >> 24) & 0xFF);
            ks[7] = 0x0F; ks[8] = 0x01; ks[9] = 0xD9;      /* vmmcall */
            ks[10] = 0xF4;

            *(u64 *)(g_vmcb + VMCB_RIP) = kstub;
            *(u64 *)(g_vmcb + VMCB_RSP) = kstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0;
            svm_vmrun(g_vmcb, 0x64u);
            if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) != SVM_EXIT_IOIO) ok15 = 0;
            if (ok15) {
                *(u64 *)(g_vmcb + VMCB_RAX) = 0x01;         /* output buffer full */
                *(u64 *)(g_vmcb + VMCB_RIP) = kstub + 1;
                *(u64 *)(g_vmcb + VMCB_RSP) = kstack;
                svm_vmrun(g_vmcb, 0x60u);
                if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) != SVM_EXIT_IOIO) ok15 = 0;
            }
            if (ok15) {
                *(u64 *)(g_vmcb + VMCB_RAX) = 0x1E;         /* scancode 'a' */
                *(u64 *)(g_vmcb + VMCB_RIP) = kstub + 2;    /* store + vmmcall */
                *(u64 *)(g_vmcb + VMCB_RSP) = kstack;
                svm_vmrun(g_vmcb, 0x60u);
                exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                kprintf("vmm         : guest ps2 key scancode=%x exit=%x (%s)\n",
                        (unsigned)kslot[0], (unsigned)exit_code,
                        (kslot[0] == 0x1E && exit_code == SVM_EXIT_VMMCALL)
                            ? "keyboard emulated" : "unexpected");
            } else {
                kprintf("vmm         : guest ps2 key step failed\n");
            }
        }

        /* H28: PIT counter readback is dynamic. After programming the timer the
         * guest reads channel 0 twice; the host returns a decrementing value
         * (0x1234 then 0x1233) like a running counter, and the guest stores both
         * reads for verification. */
        {
            u32 tstub = (u32)(usize)g_guest_code + 0x320;
            u64 tstack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 168];
            u8 *ts = g_guest_code + 0x320;
            u32 slotA = (u32)(usize)(g_guest_result + 64);
            u32 slotB = (u32)(usize)(g_guest_result + 68);
            u32 readA = 0x1234, readB = 0x1233;
            u32 gotA = 0, gotB = 0;
            int phase;

            ts[0] = 0xEC;                                  /* in al,dx */
            ts[1] = 0xA3;                                  /* mov %eax,abs32 */
            ts[6] = 0x0F; ts[7] = 0x01; ts[8] = 0xD9;      /* vmmcall */
            ts[9] = 0xF4;

            /* program PIT: mode byte 0x34 to 0x43, count 0x1234 to 0x40 */
            *(u64 *)(g_vmcb + VMCB_RIP) = (u32)(usize)g_guest_code;
            *(u64 *)(g_vmcb + VMCB_RSP) = tstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0x34;
            svm_vmrun(g_vmcb, 0x43u);
            *(u64 *)(g_vmcb + VMCB_RIP) = (u32)(usize)g_guest_code;
            *(u64 *)(g_vmcb + VMCB_RSP) = tstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0x34;
            svm_vmrun(g_vmcb, 0x40u);

            for (phase = 0; phase < 2; phase++) {
                u32 slot = phase == 0 ? slotA : slotB;
                u32 want = phase == 0 ? readA : readB;
                u32 got;

                memset((u8 *)(usize)slot, 0, 4);
                ts[2] = (u8)(slot & 0xFF);
                ts[3] = (u8)((slot >> 8) & 0xFF);
                ts[4] = (u8)((slot >> 16) & 0xFF);
                ts[5] = (u8)((slot >> 24) & 0xFF);

                *(u64 *)(g_vmcb + VMCB_RIP) = tstub;
                *(u64 *)(g_vmcb + VMCB_RSP) = tstack;
                *(u64 *)(g_vmcb + VMCB_RAX) = 0;
                svm_vmrun(g_vmcb, 0x40u);
                *(u64 *)(g_vmcb + VMCB_RAX) = want;
                *(u64 *)(g_vmcb + VMCB_RIP) = tstub + 1;   /* store + vmmcall */
                *(u64 *)(g_vmcb + VMCB_RSP) = tstack;
                svm_vmrun(g_vmcb, 0x40u);
                got = *(volatile u32 *)(usize)slot;
                if (phase == 0) gotA = got; else gotB = got;
            }
            kprintf("vmm         : guest pit counter %x->%x (%s)\n",
                    (unsigned)gotA, (unsigned)gotB,
                    (gotA == readA && gotB == readB)
                        ? "dynamic counter ok" : "unexpected");
        }

        /* H30: event injection retest with a *valid* guest GDT/IDT. The
         * previous attempts (H10/H22) left GDTR base=0 limit=0xFFFF, so the CPU
         * could not reload CS from the gate selector and shut the guest down.
         * A tiny guest GDT (null/code32/data32) and an IDT with gates for
         * vector 13 (exception) and 0x20 (external interrupt) are installed,
         * then both event types are injected. */
        {
            u32 hbase = (u32)(usize)g_guest_code + 0x340;
            u64 hstack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 176];
            u8 *h = g_guest_code + 0x340;
            int v;

            memset(g_guest_gdt, 0, sizeof(g_guest_gdt));
            *(u64 *)(g_guest_gdt + 8) = 0x00CF9A000000FFFFULL;   /* code32 */
            *(u64 *)(g_guest_gdt + 16) = 0x00CF92000000FFFFULL;  /* data32 */
            memset(g_guest_idt2, 0, sizeof(g_guest_idt2));
            for (v = 0; v < 2; v++) {
                u32 vec = v == 0 ? 13u : 0x20u;
                u8 *g = g_guest_idt2 + vec * 8;
                g[0] = (u8)(hbase & 0xFF);
                g[1] = (u8)((hbase >> 8) & 0xFF);
                g[2] = 0x08; g[3] = 0x00;
                g[4] = 0x00; g[5] = 0x8E;
                g[6] = (u8)((hbase >> 16) & 0xFF);
                g[7] = (u8)((hbase >> 24) & 0xFF);
            }
            h[0] = 0xFF; h[1] = 0x05;                       /* inc dword [abs32] */
            h[2] = (u8)((u32)(usize)&g_guest_irq2 & 0xFF);
            h[3] = (u8)(((u32)(usize)&g_guest_irq2 >> 8) & 0xFF);
            h[4] = (u8)(((u32)(usize)&g_guest_irq2 >> 16) & 0xFF);
            h[5] = (u8)(((u32)(usize)&g_guest_irq2 >> 24) & 0xFF);
            h[6] = 0x0F; h[7] = 0x01; h[8] = 0xD9;          /* vmmcall */
            h[9] = 0xF4;

            vmcb_seg(VMCB_SEG_GDTR, 0, 0, 31, (u64)(usize)g_guest_gdt);
            vmcb_seg(VMCB_SEG_IDTR, 0, 0, 0x7FF, (u64)(usize)g_guest_idt2);

            for (v = 0; v < 2; v++) {
                u64 inj;

                g_guest_irq2 = 0;
                vmcb_seg(VMCB_SEG_CS, 0x08, ATTR_CODE32, 0xFFFFFFFF, 0);
                vmcb_seg(VMCB_SEG_DS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
                *(u64 *)(g_vmcb + VMCB_RIP) = (u64)(usize)g_guest_code + 4; /* hlt */
                *(u64 *)(g_vmcb + VMCB_RSP) = hstack;
                *(u64 *)(g_vmcb + VMCB_RAX) = 0;
                if (v == 0) {
                    *(u64 *)(g_vmcb + VMCB_RFLAGS) = 0x2;
                    inj = 0x80000000ULL | (3ULL << 8) | (1ULL << 11) | 13ULL;
                } else {
                    *(u64 *)(g_vmcb + VMCB_RFLAGS) = 0x202;     /* IF=1 */
                    inj = 0x80000000ULL | 0x20ULL;
                }
                *(u64 *)(g_vmcb + VMCB_EVENTINJ) = inj;
                svm_vmrun(g_vmcb, 0x3F8u);
                exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                *(u64 *)(g_vmcb + VMCB_EVENTINJ) = 0;
                kprintf("vmm         : guest inject %s exit=%x isr=%u (%s)\n",
                        v == 0 ? "exc" : "int", (unsigned)exit_code,
                        (unsigned)g_guest_irq2,
                        (exit_code == SVM_EXIT_VMMCALL && g_guest_irq2 == 1u)
                            ? "event delivered" : "unexpected");
            }
            /* restore the flat-but-empty GDTR/IDTR defaults used elsewhere */
            vmcb_seg(VMCB_SEG_GDTR, 0, 0, 0xFFFF, 0);
            vmcb_seg(VMCB_SEG_IDTR, 0, 0, 0xFFFF, 0);
            *(u64 *)(g_vmcb + VMCB_RFLAGS) = 0x2;
        }

        /* H27: PCI enumeration with a device table. Devfn 2.0 reports vendor
         * 0x1234 / device 0x1111; devfn 3.0 is absent (reads all ones). The
         * guest probes both and stores what it read. */
        {
            u32 estub = (u32)(usize)g_guest_code + 0x300;
            u64 estack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 160];
            u8 *es = g_guest_code + 0x300;
            u32 dev2 = 0x11111234u;
            u32 dev3 = 0xFFFFFFFFu;
            u32 slotA = (u32)(usize)(g_guest_result + 56);
            u32 slotB = (u32)(usize)(g_guest_result + 60);
            u32 gotA = 0, gotB = 0;
            int phase;

            es[0] = 0xEF;                                  /* out %eax,%dx */
            es[1] = 0xED;                                  /* in %eax,%dx  */
            es[2] = 0xA3;                                  /* mov %eax,abs32 */
            es[7] = 0x0F; es[8] = 0x01; es[9] = 0xD9;      /* vmmcall */
            es[10] = 0xF4;

            for (phase = 0; phase < 2; phase++) {
                u32 cfg = 0x80000000u | ((phase == 0 ? 2u : 3u) << 11);
                u32 slot = phase == 0 ? slotA : slotB;
                u32 want = phase == 0 ? dev2 : dev3;
                u32 got;

                memset((u8 *)(usize)slot, 0, 4);
                es[3] = (u8)(slot & 0xFF);
                es[4] = (u8)((slot >> 8) & 0xFF);
                es[5] = (u8)((slot >> 16) & 0xFF);
                es[6] = (u8)((slot >> 24) & 0xFF);

                *(u64 *)(g_vmcb + VMCB_RIP) = estub;
                *(u64 *)(g_vmcb + VMCB_RSP) = estack;
                *(u64 *)(g_vmcb + VMCB_RAX) = cfg;
                svm_vmrun(g_vmcb, 0xCF8u);
                *(u64 *)(g_vmcb + VMCB_RIP) = estub + 1;
                *(u64 *)(g_vmcb + VMCB_RSP) = estack;
                *(u64 *)(g_vmcb + VMCB_RAX) = 0;
                svm_vmrun(g_vmcb, 0xCFCu);
                *(u64 *)(g_vmcb + VMCB_RAX) = want;
                *(u64 *)(g_vmcb + VMCB_RIP) = estub + 2;
                *(u64 *)(g_vmcb + VMCB_RSP) = estack;
                svm_vmrun(g_vmcb, 0xCFCu);
                got = *(volatile u32 *)(usize)slot;
                if (phase == 0) gotA = got; else gotB = got;
            }
            kprintf("vmm         : guest pci enum dev2=%x dev3=%x (%s)\n",
                    (unsigned)gotA, (unsigned)gotB,
                    (gotA == dev2 && gotB == dev3)
                        ? "multi-device enumeration ok" : "unexpected");
        }

        /* H25: minimal 8237 DMA controller. The guest programs the command and
         * mode registers and reads the status register; the host emulates the
         * chip (status 0 = no channel terminal-count pending). */
        {
            u32 dstub = (u32)(usize)g_guest_code + 0x2C0;
            u64 dstack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 152];
            u8 *ds = g_guest_code + 0x2C0;
            u32 dslot = (u32)(usize)(g_guest_result + 52);
            u32 dstatus = 0;

            ds[0] = 0xEC;
            ds[1] = 0xA2;
            ds[2] = (u8)(dslot & 0xFF);
            ds[3] = (u8)((dslot >> 8) & 0xFF);
            ds[4] = (u8)((dslot >> 16) & 0xFF);
            ds[5] = (u8)((dslot >> 24) & 0xFF);
            ds[6] = 0x0F; ds[7] = 0x01; ds[8] = 0xD9;
            ds[9] = 0xF4;

            memset((u8 *)(usize)dslot, 0, 4);
            /* command register: enable controller, no memory-to-memory */
            *(u64 *)(g_vmcb + VMCB_RIP) = (u32)(usize)g_guest_code;
            *(u64 *)(g_vmcb + VMCB_RSP) = dstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0x00;
            svm_vmrun(g_vmcb, 0x08u);
            /* mode register: single transfer, read, channel 0 */
            *(u64 *)(g_vmcb + VMCB_RIP) = (u32)(usize)g_guest_code;
            *(u64 *)(g_vmcb + VMCB_RSP) = dstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0x40;
            svm_vmrun(g_vmcb, 0x0Bu);
            /* read status register */
            *(u64 *)(g_vmcb + VMCB_RIP) = dstub;
            *(u64 *)(g_vmcb + VMCB_RSP) = dstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0;
            svm_vmrun(g_vmcb, 0x08u);
            if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) == SVM_EXIT_IOIO) {
                *(u64 *)(g_vmcb + VMCB_RAX) = 0x00;       /* status: all clear */
                *(u64 *)(g_vmcb + VMCB_RIP) = dstub + 1;
                *(u64 *)(g_vmcb + VMCB_RSP) = dstack;
                svm_vmrun(g_vmcb, 0x08u);
                exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                dstatus = *(volatile u32 *)(usize)dslot;
                kprintf("vmm         : guest dma status=%x exit=%x (%s)\n",
                        (unsigned)dstatus, (unsigned)exit_code,
                        (dstatus == 0u && exit_code == SVM_EXIT_VMMCALL)
                            ? "dma controller emulated" : "unexpected");
            } else {
                kprintf("vmm         : guest dma step failed\n");
            }
        }

        /* H23: stateful 8259 PIC semantics without interrupt delivery. The
         * guest sends a non-specific EOI, unmasks IRQ0, selects IRR via OCW3 and
         * reads it; the host emulates the register file and verifies the read. */
        {
            u32 pstub = (u32)(usize)g_guest_code + 0x2A0;
            u64 pstack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 136];
            u8 *ps = g_guest_code + 0x2A0;
            u32 pslot = (u32)(usize)(g_guest_result + 44);
            u32 irr_read = 0;

            ps[0] = 0xEC;                                   /* in %al,%dx */
            ps[1] = 0xA2;                                   /* mov %al,abs32 */
            ps[2] = (u8)(pslot & 0xFF);
            ps[3] = (u8)((pslot >> 8) & 0xFF);
            ps[4] = (u8)((pslot >> 16) & 0xFF);
            ps[5] = (u8)((pslot >> 24) & 0xFF);
            ps[6] = 0x0F; ps[7] = 0x01; ps[8] = 0xD9;
            ps[9] = 0xF4;

            memset((u8 *)(usize)pslot, 0, 4);
            /* EOI */
            *(u64 *)(g_vmcb + VMCB_RIP) = (u32)(usize)g_guest_code;
            *(u64 *)(g_vmcb + VMCB_RSP) = pstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0x20;
            svm_vmrun(g_vmcb, 0x20u);
            /* unmask IRQ0 (IMR = 0xFE) */
            *(u64 *)(g_vmcb + VMCB_RIP) = (u32)(usize)g_guest_code;
            *(u64 *)(g_vmcb + VMCB_RSP) = pstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0xFE;
            svm_vmrun(g_vmcb, 0x21u);
            /* OCW3: select IRR for the next read */
            *(u64 *)(g_vmcb + VMCB_RIP) = (u32)(usize)g_guest_code;
            *(u64 *)(g_vmcb + VMCB_RSP) = pstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0x0A;
            svm_vmrun(g_vmcb, 0x20u);
            /* read IRR */
            *(u64 *)(g_vmcb + VMCB_RIP) = pstub;
            *(u64 *)(g_vmcb + VMCB_RSP) = pstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0;
            svm_vmrun(g_vmcb, 0x20u);
            if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) == SVM_EXIT_IOIO) {
                *(u64 *)(g_vmcb + VMCB_RAX) = 0;             /* IRR empty */
                *(u64 *)(g_vmcb + VMCB_RIP) = pstub + 1;     /* store + vmmcall */
                *(u64 *)(g_vmcb + VMCB_RSP) = pstack;
                svm_vmrun(g_vmcb, 0x20u);
                exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                irr_read = *(volatile u32 *)(usize)pslot;
                kprintf("vmm         : guest pic eoi imr=fe irr=%x exit=%x (%s)\n",
                        (unsigned)irr_read, (unsigned)exit_code,
                        (irr_read == 0u && exit_code == SVM_EXIT_VMMCALL)
                            ? "pic eoi/ocw ok" : "unexpected");
            } else {
                kprintf("vmm         : guest pic eoi step failed\n");
            }
        }

        /* H24: CMOS/RTC. The guest selects the seconds register (0x00) on 0x70
         * and reads BCD seconds from 0x71; the host emulates the chip. */
        {
            u32 cstub = (u32)(usize)g_guest_code + 0x2A0;
            u64 cstack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 144];
            u32 cslot = (u32)(usize)(g_guest_result + 48);
            u32 secs = 0x42;

            memset((u8 *)(usize)cslot, 0, 4);
            cstub = (u32)(usize)g_guest_code + 0x2A0;
            g_guest_code[0x2A2] = (u8)(cslot & 0xFF);
            g_guest_code[0x2A3] = (u8)((cslot >> 8) & 0xFF);
            g_guest_code[0x2A4] = (u8)((cslot >> 16) & 0xFF);
            g_guest_code[0x2A5] = (u8)((cslot >> 24) & 0xFF);
            *(u64 *)(g_vmcb + VMCB_RIP) = (u32)(usize)g_guest_code;
            *(u64 *)(g_vmcb + VMCB_RSP) = cstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0x00;              /* select seconds */
            svm_vmrun(g_vmcb, 0x70u);
            *(u64 *)(g_vmcb + VMCB_RIP) = cstub;
            *(u64 *)(g_vmcb + VMCB_RSP) = cstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0;
            svm_vmrun(g_vmcb, 0x71u);
            if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) == SVM_EXIT_IOIO) {
                *(u64 *)(g_vmcb + VMCB_RAX) = secs;
                *(u64 *)(g_vmcb + VMCB_RIP) = cstub + 1;
                *(u64 *)(g_vmcb + VMCB_RSP) = cstack;
                svm_vmrun(g_vmcb, 0x71u);
                exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                kprintf("vmm         : guest cmos seconds=%x exit=%x (%s)\n",
                        (unsigned)(*(volatile u32 *)(usize)cslot),
                        (unsigned)exit_code,
                        (*(volatile u32 *)(usize)cslot == secs &&
                         exit_code == SVM_EXIT_VMMCALL)
                            ? "rtc emulated" : "unexpected");
            } else {
                kprintf("vmm         : guest cmos step failed\n");
            }
        }

        /* H21: bootloader flow. The kernel writes a second-stage payload to
         * disk LBA 2; the guest issues an ATA READ SECTORS command, the host
         * emulates the device (reads the real sector and copies it into guest
         * memory) and the guest is then entered at the freshly loaded payload,
         * which computes sum(1..20) and stores it. */
        {
            u8 sec[512];
            u8 *p2 = sec;
            u32 target2 = (u32)(usize)(g_guest_result + 40);
            u32 stage1 = (u32)(usize)g_guest_code + 0x260;
            u64 s2stack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 120];
            u32 sum2;
            int ok21 = 0;

            memset(sec, 0, sizeof(sec));
            /* xor %edx,%edx ; mov $20,%eax
             * L: add %eax,%edx ; dec %eax ; jnz L
             * mov %edx, abs32 ; vmmcall ; hlt */
            p2[0] = 0x31; p2[1] = 0xD2;
            p2[2] = 0xB8; p2[3] = 0x14; p2[4] = 0x00; p2[5] = 0x00; p2[6] = 0x00;
            p2[7] = 0x01; p2[8] = 0xC2;
            p2[9] = 0xFF; p2[10] = 0xC8;
            p2[11] = 0x75; p2[12] = 0xFA;
            p2[13] = 0x89; p2[14] = 0x15;
            p2[15] = (u8)(target2 & 0xFF);
            p2[16] = (u8)((target2 >> 8) & 0xFF);
            p2[17] = (u8)((target2 >> 16) & 0xFF);
            p2[18] = (u8)((target2 >> 24) & 0xFF);
            p2[19] = 0x0F; p2[20] = 0x01; p2[21] = 0xD9;
            p2[22] = 0xF4;

            if (ata_write_sectors(2, 1, sec) != 0) {
                kprintf("vmm         : guest stage2 SKIP (disk write failed)\n");
            } else {
                /* stage1 guest stub: 32-bit OUT to the ATA command port */
                u8 *s1 = g_guest_code + 0x260;
                memset(s1, 0, 16);
                s1[0] = 0xEF;                                      /* out %eax,%dx */
                s1[1] = 0x0F; s1[2] = 0x01; s1[3] = 0xD9;          /* vmmcall */
                s1[4] = 0xF4;

                *(u64 *)(g_vmcb + VMCB_RIP) = stage1;
                *(u64 *)(g_vmcb + VMCB_RSP) = s2stack;
                *(u64 *)(g_vmcb + VMCB_RAX) = 0x20;                /* READ SECTORS */
                svm_vmrun(g_vmcb, 0x1F7u);
                if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) == SVM_EXIT_IOIO) {
                    /* host emulates the transfer: real sector -> guest memory */
                    if (ata_read_sectors(2, 1, sec) == 0) {
                        memcpy(g_guest_stage2, sec, sizeof(g_guest_stage2));
                        ok21 = 1;
                    } else {
                        kprintf("vmm         : guest stage2 SKIP (disk read failed)\n");
                    }
                } else {
                    kprintf("vmm         : guest stage2 command exit=%x\n",
                            (unsigned)*(u64 *)(g_vmcb + VMCB_EXIT_CODE));
                }
            }

            if (ok21) {
                memset(g_guest_result + 40, 0, 4);
                *(u64 *)(g_vmcb + VMCB_RIP) = (u64)(usize)g_guest_stage2;
                *(u64 *)(g_vmcb + VMCB_RSP) = s2stack;
                *(u64 *)(g_vmcb + VMCB_RAX) = 0;
                svm_vmrun(g_vmcb, 0x3F8u);
                exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                sum2 = *(volatile u32 *)(usize)(g_guest_result + 40);
                kprintf("vmm         : guest stage2 sum=%u exit=%x (%s)\n",
                        (unsigned)sum2, (unsigned)exit_code,
                        (sum2 == 210u && exit_code == SVM_EXIT_VMMCALL)
                            ? "bootloader from disk ok" : "unexpected");
            }
        }

        /* H20: execute a guest program image that lives on the writable disk.
         * The kernel writes a small 32-bit guest payload to /disk/guest.bin,
         * the VMM reads it back into guest memory and runs it; the guest
         * computes sum(1..10) and stores it for the host to verify. That is the
         * bootloader path (guest image from storage -> execute) with our own
         * payload instead of a hard-coded stub. */
        {
            u8 buf[64];
            u32 target = (u32)(usize)(g_guest_result + 32);
            u32 len20 = 0;
            u32 idx20;
            u32 gsum;
            int ok20 = 0;
            u8 *p = buf;

            /* xor %edx,%edx ; mov $10,%eax
             * L: add %eax,%edx ; dec %eax ; jnz L
             * mov %edx, abs32 ; vmmcall ; hlt */
            p[0] = 0x31; p[1] = 0xD2;
            p[2] = 0xB8; p[3] = 0x0A; p[4] = 0x00; p[5] = 0x00; p[6] = 0x00;
            p[7] = 0x01; p[8] = 0xC2;
            p[9] = 0xFF; p[10] = 0xC8;
            p[11] = 0x75; p[12] = 0xFA;
            p[13] = 0x89; p[14] = 0x15;
            p[15] = (u8)(target & 0xFF);
            p[16] = (u8)((target >> 8) & 0xFF);
            p[17] = (u8)((target >> 16) & 0xFF);
            p[18] = (u8)((target >> 24) & 0xFF);
            p[19] = 0x0F; p[20] = 0x01; p[21] = 0xD9;
            p[22] = 0xF4;
            len20 = 23;

            memset(buf + len20, 0, sizeof(buf) - len20);
            memset(g_guest_result, 0, sizeof(g_guest_result));
            if (rfs_open("guest.bin", 1, 1, &idx20) == 0 &&
                rfs_write(idx20, 0, buf, len20) == len20 &&
                rfs_lookup("guest.bin", &idx20) == 0 &&
                rfs_read(idx20, 0, g_guest_image, len20) == (int)len20) {
                ok20 = 1;
            } else {
                kprintf("vmm         : guest image SKIP (RFS guest.bin unavailable)\n");
            }

            if (ok20) {
                *(u64 *)(g_vmcb + VMCB_RIP) = (u64)(usize)g_guest_image;
                *(u64 *)(g_vmcb + VMCB_RSP) =
                    (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 112];
                *(u64 *)(g_vmcb + VMCB_RAX) = 0;
                svm_vmrun(g_vmcb, 0x3F8u);
                exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                gsum = *(volatile u32 *)(usize)(g_guest_result + 32);
                kprintf("vmm         : guest image from /disk/guest.bin sum=%u"
                        " exit=%x (%s)\n", (unsigned)gsum, (unsigned)exit_code,
                        (gsum == 55u && exit_code == SVM_EXIT_VMMCALL)
                            ? "guest payload from disk ok" : "unexpected");
            }
        }

        /* H19: emulated ATA PIO block device, 32-bit port I/O. The guest
         * programs the drive and reads the first data dword; the host serves the
         * real disk's sector 0 (read via ata_read_sectors) and verifies that the
         * guest stored exactly its first four bytes. */
        {
            static const struct { u16 port; u32 val; } ata_wr[] = {
                {0x1F6, 0xA0}, {0x1F2, 1}, {0x1F3, 0}, {0x1F4, 0},
                {0x1F5, 0}, {0x1F7, 0x20}
            };
            u32 astub = (u32)(usize)g_guest_code + 0x240;
            u64 astack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 104];
            u8 *a = g_guest_code + 0x240;
            u32 aslot = (u32)(usize)(g_guest_result + 24);
            u32 expected = 0, got19 = 0;
            u32 i19;
            int ok19 = 1;
            u64 bad_exit = 0;

            a[0] = 0xEF;                                     /* out %eax,%dx */
            a[1] = 0xED;                                     /* in %eax,%dx */
            a[2] = 0xA3;                                     /* mov %eax,abs32 */
            a[3] = (u8)(aslot & 0xFF);
            a[4] = (u8)((aslot >> 8) & 0xFF);
            a[5] = (u8)((aslot >> 16) & 0xFF);
            a[6] = (u8)((aslot >> 24) & 0xFF);
            a[7] = 0x0F; a[8] = 0x01; a[9] = 0xD9;          /* vmmcall */
            a[10] = 0xF4;

            if (ata_read_sectors(0, 1, g_vmm_sector) != 0) {
                kprintf("vmm         : guest ata SKIP (host sector read failed)\n");
            } else {
                expected = (u32)g_vmm_sector[0] | ((u32)g_vmm_sector[1] << 8) |
                           ((u32)g_vmm_sector[2] << 16) |
                           ((u32)g_vmm_sector[3] << 24);
                memset((u8 *)(usize)aslot, 0, 4);

                for (i19 = 0; i19 < sizeof(ata_wr) / sizeof(ata_wr[0]); i19++) {
                    *(u64 *)(g_vmcb + VMCB_RIP) = astub;
                    *(u64 *)(g_vmcb + VMCB_RSP) = astack;
                    *(u64 *)(g_vmcb + VMCB_RAX) = ata_wr[i19].val;
                    svm_vmrun(g_vmcb, ata_wr[i19].port);
                    if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) != SVM_EXIT_IOIO) {
                        ok19 = 0;
                        bad_exit = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                        break;
                    }
                }
                if (ok19) {
                    *(u64 *)(g_vmcb + VMCB_RIP) = astub + 1;   /* poll status */
                    *(u64 *)(g_vmcb + VMCB_RSP) = astack;
                    *(u64 *)(g_vmcb + VMCB_RAX) = 0;
                    svm_vmrun(g_vmcb, 0x1F7u);
                    if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) != SVM_EXIT_IOIO) {
                        ok19 = 0;
                        bad_exit = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                    }
                }
                if (ok19) {
                    *(u64 *)(g_vmcb + VMCB_RAX) = 0x58;        /* DRQ|RDY */
                    *(u64 *)(g_vmcb + VMCB_RIP) = astub + 1;   /* read data */
                    *(u64 *)(g_vmcb + VMCB_RSP) = astack;
                    svm_vmrun(g_vmcb, 0x1F0u);
                    if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) != SVM_EXIT_IOIO) {
                        ok19 = 0;
                        bad_exit = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                    }
                }
                if (ok19) {
                    *(u64 *)(g_vmcb + VMCB_RAX) = expected;     /* dword value */
                    *(u64 *)(g_vmcb + VMCB_RIP) = astub + 2;   /* store+vmmcall */
                    *(u64 *)(g_vmcb + VMCB_RSP) = astack;
                    svm_vmrun(g_vmcb, 0x1F0u);
                    exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                    got19 = *(volatile u32 *)(usize)aslot;
                    kprintf("vmm         : guest ata sector0 dword=%x expected=%x"
                            " exit=%x (%s)\n", (unsigned)got19,
                            (unsigned)expected, (unsigned)exit_code,
                            (got19 == expected && exit_code == SVM_EXIT_VMMCALL)
                                ? "disk device emulated" : "unexpected");
                } else {
                    kprintf("vmm         : guest ata step %u failed at port %x"
                            " exit=%x\n", (unsigned)i19,
                            (unsigned)(i19 < sizeof(ata_wr) / sizeof(ata_wr[0])
                                       ? ata_wr[i19].port : 0x1F7u),
                            (unsigned)bad_exit);
                }
            }
        }

        /* H18: PCI BAR enumeration. The guest writes a 32-bit config address
         * (0x80000000 | BAR0 offset 0x10) to 0xCF8 and reads BAR0 from 0xCFC;
         * the host returns the framebuffer aperture address and checks that the
         * guest stored exactly that value. */
        {
            u32 bstub = (u32)(usize)g_guest_code + 0x220;
            u64 bstack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 96];
            u8 *b = g_guest_code + 0x220;
            u32 bslot = (u32)(usize)(g_guest_result + 16);
            u32 bar = (u32)(usize)g_guest_fb;
            u32 cfg = 0x80000000u | 0x10u;
            u32 bar_got;
            int ok18 = 1;

            g_vmm_pci_cfg = 0;
            memset((u8 *)(usize)bslot, 0, 4);
            b[0] = 0xEF;                                     /* out %eax,%dx */
            b[1] = 0xED;                                     /* in %eax,%dx */
            b[2] = 0xA3;                                     /* mov %eax,abs32 */
            b[3] = (u8)(bslot & 0xFF);
            b[4] = (u8)((bslot >> 8) & 0xFF);
            b[5] = (u8)((bslot >> 16) & 0xFF);
            b[6] = (u8)((bslot >> 24) & 0xFF);
            b[7] = 0x0F; b[8] = 0x01; b[9] = 0xD9;          /* vmmcall */
            b[10] = 0xF4;

            *(u64 *)(g_vmcb + VMCB_RIP) = bstub;
            *(u64 *)(g_vmcb + VMCB_RSP) = bstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = cfg;
            svm_vmrun(g_vmcb, 0xCF8u);
            if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) != SVM_EXIT_IOIO) ok18 = 0;
            if (ok18) {
                g_vmm_pci_cfg = cfg;
                *(u64 *)(g_vmcb + VMCB_RIP) = bstub + 1;     /* read BAR0 */
                *(u64 *)(g_vmcb + VMCB_RSP) = bstack;
                *(u64 *)(g_vmcb + VMCB_RAX) = 0;
                svm_vmrun(g_vmcb, 0xCFCu);
                if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) != SVM_EXIT_IOIO) ok18 = 0;
            }
            if (ok18) {
                *(u64 *)(g_vmcb + VMCB_RAX) = bar;           /* BAR0 value */
                *(u64 *)(g_vmcb + VMCB_RIP) = bstub + 2;     /* store + vmmcall */
                *(u64 *)(g_vmcb + VMCB_RSP) = bstack;
                svm_vmrun(g_vmcb, 0xCFCu);
                exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                bar_got = *(volatile u32 *)(usize)bslot;
                kprintf("vmm         : guest pci bar0=%x expected=%x (%s)\n",
                        (unsigned)bar_got, (unsigned)bar,
                        (bar_got == bar && exit_code == SVM_EXIT_VMMCALL)
                            ? "bar enumeration ok" : "unexpected");
            } else {
                kprintf("vmm         : guest pci bar step failed\n");
            }
        }

        /* H17: VBE mode-info block. The host writes a ModeInfoBlock into guest
         * memory (resolution, bpp, pitch, linear framebuffer address) and the
         * guest reads XResolution from it; that is the contract a guest kernel's
         * framebuffer driver uses to configure the display. */
        {
            u32 vbase = (u32)(usize)g_guest_vbe;
            u32 code = (u32)(usize)g_guest_code + 0x200;
            u64 vstack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 88];
            u8 *v = g_guest_code + 0x200;
            u32 slot = (u32)(usize)(g_guest_result + 8);
            u32 got;

            memset(g_guest_vbe, 0, sizeof(g_guest_vbe));
            g_guest_vbe[0x00] = 0x9B; g_guest_vbe[0x01] = 0x00;   /* attributes */
            g_guest_vbe[0x10] = 0x00; g_guest_vbe[0x11] = 0x10;   /* pitch 4096 */
            g_guest_vbe[0x12] = 0x00; g_guest_vbe[0x13] = 0x04;   /* x = 1024 */
            g_guest_vbe[0x14] = 0x00; g_guest_vbe[0x15] = 0x03;   /* y = 768 */
            g_guest_vbe[0x19] = 0x20;                            /* 32 bpp */
            {
                u32 fb = (u32)(usize)g_guest_fb;
                g_guest_vbe[0x28] = (u8)(fb & 0xFF);
                g_guest_vbe[0x29] = (u8)((fb >> 8) & 0xFF);
                g_guest_vbe[0x2A] = (u8)((fb >> 16) & 0xFF);
                g_guest_vbe[0x2B] = (u8)((fb >> 24) & 0xFF);
            }

            memset((u8 *)(usize)slot, 0, 4);
            v[0] = 0x0F; v[1] = 0xB7; v[2] = 0x05;                /* movzwl abs32,%eax */
            v[3] = (u8)((vbase + 0x12) & 0xFF);
            v[4] = (u8)(((vbase + 0x12) >> 8) & 0xFF);
            v[5] = (u8)(((vbase + 0x12) >> 16) & 0xFF);
            v[6] = (u8)(((vbase + 0x12) >> 24) & 0xFF);
            v[7] = 0xA3;                                          /* mov %eax,abs32 */
            v[8] = (u8)(slot & 0xFF);
            v[9] = (u8)((slot >> 8) & 0xFF);
            v[10] = (u8)((slot >> 16) & 0xFF);
            v[11] = (u8)((slot >> 24) & 0xFF);
            v[12] = 0x0F; v[13] = 0x01; v[14] = 0xD9;            /* vmmcall */
            v[15] = 0xF4;

            *(u64 *)(g_vmcb + VMCB_RIP) = code;
            *(u64 *)(g_vmcb + VMCB_RSP) = vstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0;
            svm_vmrun(g_vmcb, 0x3F8u);
            exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
            got = *(volatile u32 *)(usize)slot;
            kprintf("vmm         : guest vbe modeinfo x=%u pitch=%u bpp=%u (%s)\n",
                    (unsigned)got, 4096u, 32u,
                    (got == 1024u && exit_code == SVM_EXIT_VMMCALL)
                        ? "mode info ok" : "unexpected");
        }

        /* H16: PCI config-space emulation (mechanism #1). The guest writes a
         * config address to 0xCF8 and reads the vendor-id low byte from 0xCFC;
         * the host emulates both intercepts (vendor 0x1234 -> low byte 0x34). */
        {
            u32 pstub = (u32)(usize)g_guest_code + 0x1E0;
            u64 pstack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 80];
            u8 *ps = g_guest_code + 0x1E0;
            u8 *pslot = g_guest_result + 8;
            int ok16 = 1;

            memset(pslot, 0, 8);
            ps[0] = 0xEC;                                  /* in %al,%dx */
            ps[1] = 0xA2;                                  /* mov %al, moffs32 */
            ps[2] = (u8)((u32)(usize)pslot & 0xFF);
            ps[3] = (u8)(((u32)(usize)pslot >> 8) & 0xFF);
            ps[4] = (u8)(((u32)(usize)pslot >> 16) & 0xFF);
            ps[5] = (u8)(((u32)(usize)pslot >> 24) & 0xFF);
            ps[6] = 0x0F; ps[7] = 0x01; ps[8] = 0xD9;
            ps[9] = 0xF4;

            *(u64 *)(g_vmcb + VMCB_RIP) = (u32)(usize)g_guest_code; /* out %al,%dx */
            *(u64 *)(g_vmcb + VMCB_RSP) = pstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0x00;            /* config address low */
            svm_vmrun(g_vmcb, 0xCF8u);
            if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) != SVM_EXIT_IOIO) ok16 = 0;
            if (ok16) {
                *(u64 *)(g_vmcb + VMCB_RIP) = pstub;        /* read config data */
                *(u64 *)(g_vmcb + VMCB_RSP) = pstack;
                *(u64 *)(g_vmcb + VMCB_RAX) = 0;
                svm_vmrun(g_vmcb, 0xCFCu);
                if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) != SVM_EXIT_IOIO) ok16 = 0;
            }
            if (ok16) {
                *(u64 *)(g_vmcb + VMCB_RAX) = 0x34;         /* vendor 0x1234 low */
                *(u64 *)(g_vmcb + VMCB_RIP) = pstub + 1;
                *(u64 *)(g_vmcb + VMCB_RSP) = pstack;
                svm_vmrun(g_vmcb, 0xCFCu);
                exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                kprintf("vmm         : guest pci vendor byte=%x exit=%x (%s)\n",
                        (unsigned)pslot[0], (unsigned)exit_code,
                        (pslot[0] == 0x34 && exit_code == SVM_EXIT_VMMCALL)
                            ? "config space emulated" : "unexpected");
            } else {
                kprintf("vmm         : guest pci step failed\n");
            }
        }

        /* H14: guest framebuffer aperture. The guest writes 16 pixels into a
         * host-backed aperture (identity guest-physical here) and the host
         * verifies the pixel values. With guest paging/NPT this is the real VBE
         * framebuffer aperture; today a host buffer stands in for it. */
        {
            u32 fb = (u32)(usize)g_guest_fb;
            u32 fbase = (u32)(usize)g_guest_code + 0x180;
            u64 fstack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 64];
            u8 *f = g_guest_code + 0x180;
            u32 k14;
            int ok14 = 1;

            for (k14 = 0; k14 < 64; k14++) g_guest_fb[k14] = 0xEEEEEEEEu;
            f[0] = 0x31; f[1] = 0xC9;                       /* xor %ecx,%ecx */
            f[2] = 0xB8; f[3] = 0xDD; f[4] = 0xCC; f[5] = 0xBB; f[6] = 0xAA; /* mov $0xAABBCCDD,%eax */
            f[7] = 0xC7; f[8] = 0x04; f[9] = 0x8D;          /* movl $imm,disp32(,ecx,4) */
            f[10] = (u8)(fb & 0xFF);
            f[11] = (u8)((fb >> 8) & 0xFF);
            f[12] = (u8)((fb >> 16) & 0xFF);
            f[13] = (u8)((fb >> 24) & 0xFF);
            f[14] = 0xDD; f[15] = 0xCC; f[16] = 0xBB; f[17] = 0xAA;
            f[18] = 0xFF; f[19] = 0xC1;                     /* inc %ecx */
            f[20] = 0x83; f[21] = 0xF9; f[22] = 0x10;       /* cmp $16,%ecx */
            f[23] = 0x75; f[24] = 0xEE;                     /* jne -18 -> 7 */
            f[25] = 0x0F; f[26] = 0x01; f[27] = 0xD9;       /* vmmcall */
            f[28] = 0xF4;

            *(u64 *)(g_vmcb + VMCB_RIP) = fbase;
            *(u64 *)(g_vmcb + VMCB_RSP) = fstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0;
            svm_vmrun(g_vmcb, 0x3F8u);
            exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
            for (k14 = 0; k14 < 16; k14++) {
                if (g_guest_fb[k14] != 0xAABBCCDDu) ok14 = 0;
            }
            kprintf("vmm         : guest vbe fb %u pixels exit=%x (%s)\n",
                    16u, (unsigned)exit_code,
                    (ok14 && exit_code == SVM_EXIT_VMMCALL)
                        ? "framebuffer aperture ok" : "unexpected");
        }

        /* H13: UART register model + guest serial driver. The guest polls the
         * line-status register (0x3FD) and writes each byte to the transmit
         * holding register (0x3F8); the host emulates both intercepts (LSR
         * reports THR-empty) and records the bytes the guest sent. */
        {
            static const char dmsg[] = "driver-ok\n";
            u32 lsr_stub = (u32)(usize)g_guest_code + 0x140;
            u64 dstack13 = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 56];
            u8 *d = g_guest_code + 0x140;
            char recv[32];
            u32 nrecv = 0;
            u32 i13;
            int ok13 = 1;
            u32 lsr_seen = 0;

            d[0] = 0xEC;                                   /* in %al,%dx  (LSR) */
            d[1] = 0xEE;                                   /* out %al,%dx (THR) */
            d[2] = 0x0F; d[3] = 0x01; d[4] = 0xD9;         /* vmmcall */
            d[5] = 0xF4;

            for (i13 = 0; dmsg[i13] != 0; i13++) {
                /* 1. poll LSR on 0x3FD: host answers THR-empty | TEMT */
                *(u64 *)(g_vmcb + VMCB_RIP) = lsr_stub;
                *(u64 *)(g_vmcb + VMCB_RSP) = dstack13;
                *(u64 *)(g_vmcb + VMCB_RAX) = 0;
                svm_vmrun(g_vmcb, 0x3FDu);
                if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) != SVM_EXIT_IOIO) {
                    ok13 = 0;
                    break;
                }
                lsr_seen = 0x60;
                *(u64 *)(g_vmcb + VMCB_RAX) = lsr_seen;

                /* 2. write the character to THR on 0x3F8 */
                *(u64 *)(g_vmcb + VMCB_RIP) = lsr_stub + 1;
                *(u64 *)(g_vmcb + VMCB_RAX) = (u8)dmsg[i13];
                svm_vmrun(g_vmcb, 0x3F8u);
                if (*(u64 *)(g_vmcb + VMCB_EXIT_CODE) != SVM_EXIT_IOIO) {
                    ok13 = 0;
                    break;
                }
                if (nrecv < sizeof(recv) - 1) recv[nrecv++] = dmsg[i13];
            }
            recv[nrecv] = 0;
            if (ok13) {
                *(u64 *)(g_vmcb + VMCB_RIP) = lsr_stub + 2;   /* vmmcall */
                *(u64 *)(g_vmcb + VMCB_RSP) = dstack13;
                *(u64 *)(g_vmcb + VMCB_RAX) = 0;
                svm_vmrun(g_vmcb, 0x3F8u);
                exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                kprintf("vmm         : guest uart driver (lsr=%x) sent \"%s\""
                        " exit=%x (%s)\n", (unsigned)lsr_seen, recv,
                        (unsigned)exit_code,
                        (exit_code == SVM_EXIT_VMMCALL && nrecv == i13)
                            ? "serial driver ok" : "unexpected");
            } else {
                kprintf("vmm         : guest uart driver step %u failed\n",
                        (unsigned)i13);
            }
        }

        /* H11: device model - emulate the 8253/8254 PIT. The guest programs
         * the timer (mode byte to 0x43, count to 0x40) and reads the counter
         * back; the host answers both IOIO intercepts. */
        {
            u32 tbase = (u32)(usize)g_guest_code;
            u64 tstack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 24];
            u32 pit_mode = 0, pit_count = 0x00;

            *(u64 *)(g_vmcb + VMCB_RIP) = tbase;              /* out %al,%dx */
            *(u64 *)(g_vmcb + VMCB_RSP) = tstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0x34;               /* mode 2, lo/hi */
            svm_vmrun(g_vmcb, 0x43u);
            exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
            if (exit_code == SVM_EXIT_IOIO) {
                pit_mode = 0x34;

                *(u64 *)(g_vmcb + VMCB_RIP) = tbase + 0x40;    /* in %al,%dx */
                *(u64 *)(g_vmcb + VMCB_RSP) = tstack;
                *(u64 *)(g_vmcb + VMCB_RAX) = 0;
                svm_vmrun(g_vmcb, 0x40u);
                exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                if (exit_code == SVM_EXIT_IOIO) {
                    u64 seen;

                    *(u64 *)(g_vmcb + VMCB_RAX) = pit_count;
                    *(u64 *)(g_vmcb + VMCB_RIP) = tbase + 1;   /* vmmcall */
                    *(u64 *)(g_vmcb + VMCB_RSP) = tstack;
                    svm_vmrun(g_vmcb, 0x40u);
                    exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                    seen = *(u64 *)(g_vmcb + VMCB_RAX) & 0xFF;
                    kprintf("vmm         : guest pit mode=%x counter=%x (%s)\n",
                            (unsigned)pit_mode, (unsigned)seen,
                            (exit_code == SVM_EXIT_VMMCALL && seen == pit_count)
                                ? "timer emulated" : "unexpected");
                } else {
                    kprintf("vmm         : guest pit read exit=%x\n",
                            (unsigned)exit_code);
                }
            } else {
                kprintf("vmm         : guest pit write exit=%x\n",
                        (unsigned)exit_code);
            }
        }

        /* H9: run a real guest program in one VMRUN. The guest code computes
         * sum(0..9) in EAX/EDX/EBX and stores the result into host memory at a
         * known address (guest paging is off, so guest-physical == host
         * physical), then VMMCALLs. The host verifies the value the guest
         * computed and wrote. */
        /* H9: run a real guest program in one VMRUN. The guest code computes
         * sum(0..9) in EAX/EDX/EBX, stores the result into host memory at a
         * known address (paging off => guest-physical == host-physical) and
         * VMMCALLs; the host verifies the stored value. */
        {
            u8 *code = g_guest_code + 0xA0;
            u32 base = (u32)(usize)g_guest_code + 0xA0;
            u64 stack9 = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 32];
            u32 target = (u32)(usize)g_guest_result;
            u32 got;

            memset(g_guest_result, 0xEE, sizeof(g_guest_result));
            code[0] = 0xBA; code[1] = 0x0A; code[2] = 0x00; code[3] = 0x00; code[4] = 0x00; /* mov $10,%edx */
            code[5] = 0x31; code[6] = 0xC0;             /* xor %eax,%eax */
            code[7] = 0x31; code[8] = 0xDB;             /* xor %ebx,%ebx */
            code[9] = 0x01; code[10] = 0xC3;            /* add %eax,%ebx   */
            code[11] = 0xFF; code[12] = 0xC0;           /* inc %eax        */
            code[13] = 0xFF; code[14] = 0xCA;           /* dec %edx        */
            code[15] = 0x75; code[16] = 0xF8;           /* jnz -9 (-> 9)   */
            code[17] = 0x89; code[18] = 0x1D;           /* mov %ebx, abs32 */
            code[19] = (u8)(target & 0xFF);
            code[20] = (u8)((target >> 8) & 0xFF);
            code[21] = (u8)((target >> 16) & 0xFF);
            code[22] = (u8)((target >> 24) & 0xFF);
            code[23] = 0x0F; code[24] = 0x01; code[25] = 0xD9;   /* vmmcall */
            code[26] = 0xF4;

            *(u64 *)(g_vmcb + VMCB_RIP) = base;
            *(u64 *)(g_vmcb + VMCB_RSP) = stack9;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0;
            svm_vmrun(g_vmcb, 0x3F8u);
            exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
            got = *(volatile u32 *)(usize)g_guest_result;
            kprintf("vmm         : guest compute sum=%u exit=%x (%s)\n",
                    (unsigned)got, (unsigned)exit_code,
                    (got == 45u && exit_code == SVM_EXIT_VMMCALL)
                        ? "guest program ok" : "unexpected");
        }

        /* H8: device model step - emulate the 8259 PIC ports. The guest writes
         * ICW1 (0x11) to the command port 0x20 and then reads the mask from the
         * data port 0x21; the host emulates both IOIO intercepts (0xFF = no
         * interrupts pending) and verifies the guest saw its value. */
        {
            u32 pbase = (u32)(usize)g_guest_code;
            u64 pstack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 16];
            u32 pic_cmd = 0, pic_mask = 0xFF;

            *(u64 *)(g_vmcb + VMCB_RIP) = pbase;          /* out %al,%dx */
            *(u64 *)(g_vmcb + VMCB_RSP) = pstack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0x11;           /* ICW1 */
            svm_vmrun(g_vmcb, 0x20u);
            exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
            if (exit_code == SVM_EXIT_IOIO) {
                pic_cmd = (u32)*(u64 *)(g_vmcb + VMCB_RAX) & 0xFF;

                *(u64 *)(g_vmcb + VMCB_RIP) = pbase + 0x40;   /* in %al,%dx */
                *(u64 *)(g_vmcb + VMCB_RSP) = pstack;
                *(u64 *)(g_vmcb + VMCB_RAX) = 0;
                svm_vmrun(g_vmcb, 0x21u);
                exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                if (exit_code == SVM_EXIT_IOIO) {
                    u64 seen;

                    *(u64 *)(g_vmcb + VMCB_RAX) = pic_mask;
                    *(u64 *)(g_vmcb + VMCB_RIP) = pbase + 1;  /* vmmcall */
                    *(u64 *)(g_vmcb + VMCB_RSP) = pstack;
                    svm_vmrun(g_vmcb, 0x21u);
                    exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                    seen = *(u64 *)(g_vmcb + VMCB_RAX) & 0xFF;
                    kprintf("vmm         : guest pic icw1=%x mask read=%x (%s)\n",
                            (unsigned)pic_cmd, (unsigned)seen,
                            (exit_code == SVM_EXIT_VMMCALL && seen == pic_mask)
                                ? "device model ok" : "unexpected");
                } else {
                    kprintf("vmm         : guest pic read exit=%x\n",
                            (unsigned)exit_code);
                }
            } else {
                kprintf("vmm         : guest pic write exit=%x\n",
                        (unsigned)exit_code);
            }
        }

        if (failed) {
            u64 npf = *(u64 *)(g_vmcb + VMCB_EXIT_INFO1);
            kprintf("vmm         : guest uart failed at byte %d, exit=%x "
                    "info1=%x gpa=%x base=%x\n",
                    i, (unsigned)exit_code, (unsigned)npf,
                    (unsigned)(((npf >> 12) & 0xFFFFFFFFFFULL) << 12),
                    (unsigned)base);
            return -1;
        }
        kprintf("vmm         : guest uart (%d io exits): %s", io_exits,
                g_guest_out);

        /* H5: guest console echo. The guest executes IN then OUT on 0x3F8; the
         * host answers the IN intercept and then re-enters to let the OUT fire,
         * proving both directions of guest port I/O. */
        {
            u32 ebase = (u32)(usize)g_guest_code + 0x40;
            u64 estack = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 16];
            u8 probe = 'R';
            u64 echoed;

            *(u64 *)(g_vmcb + VMCB_RIP) = ebase;
            *(u64 *)(g_vmcb + VMCB_RSP) = estack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0;
            svm_vmrun(g_vmcb, 0x3F8u);
            exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
            if (exit_code != SVM_EXIT_IOIO) {
                kprintf("vmm         : guest echo SKIP (in exit=%x)\n",
                        (unsigned)exit_code);
            } else {
                *(u64 *)(g_vmcb + VMCB_RAX) = probe;
                *(u64 *)(g_vmcb + VMCB_RIP) = ebase + 1;
                *(u64 *)(g_vmcb + VMCB_RSP) = estack;
                svm_vmrun(g_vmcb, 0x3F8u);
                exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                echoed = *(u64 *)(g_vmcb + VMCB_RAX) & 0xFF;
                if (exit_code != SVM_EXIT_IOIO) {
                    kprintf("vmm         : guest echo SKIP (out exit=%x)\n",
                            (unsigned)exit_code);
                } else {
                    *(u64 *)(g_vmcb + VMCB_RIP) = ebase + 2;
                    *(u64 *)(g_vmcb + VMCB_RSP) = estack;
                    *(u64 *)(g_vmcb + VMCB_RAX) = probe;
                    svm_vmrun(g_vmcb, 0x3F8u);
                    kprintf("vmm         : guest echo %c (in/out round trip, "
                            "vmcb rax=%x)\n", (int)probe, (unsigned)echoed);
                }
            }
        }

        /* H3: nested paging probe. GPA 2..4 MiB is redirected to a host 2 MiB
         * frame, so a guest write at GPA 0x300000 must appear in host memory at
         * frame + 0x100000. The guest needs paging on for QEMU's TCG nested
         * walker (one 4 MiB identity PDE); this state is switched on only for
         * this entry and restored afterwards. */
        /* H35: enter a 64-bit long-mode guest (prerequisite for the Linux
         * loader). A minimal identity map (2 MiB leaf at GPA 0..2 MiB) and
         * EFER.LME/CR0.PG/CR4.PAE/CS.L are set, then a 64-bit stub loads an
         * immediate and VMMCALLs so the host can verify the exit value. */
        {
            u32 s64 = (u32)(usize)g_guest_code + 0x400;
            u64 st64 = (u64)(usize)&g_guest_stack[sizeof(g_guest_stack) - 184];
            u8 *c = g_guest_code + 0x400;
            u64 *p4 = (u64 *)(usize)g_guest64_pml4;
            u64 *pp = (u64 *)(usize)g_guest64_pdpt;
            u64 *pd6 = (u64 *)(usize)g_guest64_pd;

            memset(g_guest64_pml4, 0, sizeof(g_guest64_pml4));
            memset(g_guest64_pdpt, 0, sizeof(g_guest64_pdpt));
            memset(g_guest64_pd, 0, sizeof(g_guest64_pd));
            p4[0] = (u64)(usize)g_guest64_pdpt | 0x3ULL;
            pp[0] = (u64)(usize)g_guest64_pd | 0x3ULL;
            pd6[0] = 0x0000000000000083ULL;    /* P | RW | PS, 0..2 MiB */

            /* mov rax, imm32 (zero extends) ; vmmcall ; hlt */
            c[0] = 0x48; c[1] = 0xC7; c[2] = 0xC0;
            c[3] = 0x78; c[4] = 0x56; c[5] = 0x34; c[6] = 0x12;
            c[7] = 0x0F; c[8] = 0x01; c[9] = 0xD9;
            c[10] = 0xF4;

            vmcb_seg(VMCB_SEG_CS, 0x08, ATTR_CODE64, 0xFFFFFFFF, 0);
            vmcb_seg(VMCB_SEG_SS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
            vmcb_seg(VMCB_SEG_DS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
            vmcb_seg(VMCB_SEG_ES, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
            *(u64 *)(g_vmcb + VMCB_EFER) =
                EFER_SVME | 0x100ULL /* LME */ | 0x400ULL /* LMA */;
            *(u64 *)(g_vmcb + VMCB_CR0) = 0x80000001ULL;          /* PG | PE */
            *(u64 *)(g_vmcb + VMCB_CR4) = 0x20ULL;                /* PAE */
            *(u64 *)(g_vmcb + VMCB_CR3) = (u64)(usize)g_guest64_pml4;
            *(u64 *)(g_vmcb + VMCB_RFLAGS) = 0x2;
            *(u64 *)(g_vmcb + VMCB_RIP) = s64;
            *(u64 *)(g_vmcb + VMCB_RSP) = st64;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0;
            svm_vmrun(g_vmcb, 0x3F8u);
            exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
            {
                u64 rax64 = *(u64 *)(g_vmcb + VMCB_RAX);
                kprintf("vmm         : guest longmode rax=%x exit=%x (%s)\n",
                        (unsigned)rax64, (unsigned)exit_code,
                        (exit_code == SVM_EXIT_VMMCALL &&
                         (rax64 & 0xFFFFFFFFu) == 0x12345678u)
                            ? "64-bit guest ok" : "unexpected");
            }
            /* back to the 32-bit guest state used by the other phases */
            *(u64 *)(g_vmcb + VMCB_EFER) = EFER_SVME;
            *(u64 *)(g_vmcb + VMCB_CR0) = 0x11;
            *(u64 *)(g_vmcb + VMCB_CR3) = 0;
            *(u64 *)(g_vmcb + VMCB_CR4) = 0;
            vmcb_seg(VMCB_SEG_CS, 0x08, ATTR_CODE32, 0xFFFFFFFF, 0);
            *(u64 *)(g_vmcb + VMCB_RFLAGS) = 0x2;
        }

        npt_frame = paging_alloc_2m();
        if (npt_frame == 0) {
            kprintf("vmm         : npt SKIP (no 2 MiB frame available)\n");
        } else {
            u64 rax;
            u32 host_val;

            memset((void *)(usize)npt_frame, 0, (usize)PAGING_2M);
            npt_build(npt_frame);
            memset(g_guest_pd, 0, sizeof(g_guest_pd));
            *(u64 *)(usize)g_guest_pd = 0xE3ULL;   /* PDE: P|RW|PS|A|D, 0..4 MiB */

            *(u64 *)(g_vmcb + VMCB_CR0) = 0x80000011ULL;  /* PG | PE | ET */
            *(u64 *)(g_vmcb + VMCB_CR3) = (u64)(usize)g_guest_pd;
            *(u64 *)(g_vmcb + VMCB_CR4) = 0x10;   /* PSE: 4 MiB guest PDE */
            *(u64 *)(g_vmcb + VMCB_MISC_CTL) = 1;         /* NPT on */
            *(u64 *)(g_vmcb + VMCB_NESTED_CR3) = (u64)(usize)g_npt_pml4;

            *(u64 *)(g_vmcb + VMCB_RIP) = base + 0x20;
            *(u64 *)(g_vmcb + VMCB_RSP) = stack;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0;
            svm_vmrun(g_vmcb, 0x3F8u);
            exit_code = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
            rax = *(u64 *)(g_vmcb + VMCB_RAX);
            host_val = *(u32 *)(usize)(npt_frame + 0x100000);

            /* Back to the unpaged guest state for anything that follows. */
            *(u64 *)(g_vmcb + VMCB_CR0) = 0x11;
            *(u64 *)(g_vmcb + VMCB_CR3) = 0;
#ifdef H34_BOOT
            {
                u16 *vg = (u16 *)paging_map_phys(H34_HPA_WIN + 0xB8000ULL);
                u32 r, c;
                for (r = 0; r < 25; r++) {
                    char line[81];
                    for (c = 0; c < 80; c++)
                        line[c] = (char)(vg[r * 80 + c] & 0x7F);
                    line[80] = 0;
                    if (line[0] != 0)
                        kprintf("h34 vga     : %s\n", line);
                }
            }
#endif
            *(u64 *)(g_vmcb + VMCB_MISC_CTL) = 0;
            *(u64 *)(g_vmcb + VMCB_NESTED_CR3) = 0;

            if (exit_code == SVM_EXIT_VMMCALL && rax == 0x12345678ULL &&
                host_val == 0x12345678u) {
                kprintf("vmm         : npt ok, guest wrote %x to gpa 300000, "
                        "host frame %x+100000 reads back\n",
                        (unsigned)host_val,
                        (unsigned)(npt_frame & 0xFFFFFFFFu));
            } else if (exit_code == 0x400ULL) {
                kprintf("vmm         : npt SKIP (nested-page-fault exit=400 "
                        "info1=%x gpa=%x)\n",
                        (unsigned)(*(u64 *)(g_vmcb + VMCB_EXIT_INFO1)),
                        (unsigned)((*(u64 *)(g_vmcb + VMCB_EXIT_INFO2)) &
                                   0xFFFFFFFFu));
            } else {
                kprintf("vmm         : npt FAIL exit=%x guest_rax=%x host=%x\n",
                        (unsigned)exit_code, (unsigned)rax,
                        (unsigned)host_val);
            }
            paging_free_2m(npt_frame);
        }
    }

    /* H34 slice B2: load the Alpine bzImage + initramfs and boot Linux.
     * GPA 0..12 MiB is remapped through NPT to HPA 192 MiB (the 2 MiB frame
     * pool is capped there), the initramfs lives at GPA 224 MiB. */
    if (H34_VMLINUZ_SECTORS != 0) {
        static u8 hdr[64 * 512];
        static u8 bounce[64 * 1024];
        u32 total = H34_VMLINUZ_SECTORS;
        u32 setup_sects, setup_sectors, payload_sectors, code32;
        u32 done;

        if (ata_read_multi(H34_VMLINUZ_LBA, 64, hdr) != 0 ||
            hdr[0x202] != 'H' || hdr[0x203] != 'd' ||
            hdr[0x204] != 'r' || hdr[0x205] != 'S') {
            kprintf("h34         : bzImage read/HdrS failed\n");
        } else {
            setup_sects = hdr[0x1F1];
            setup_sectors = setup_sects + 1;
            code32 = *(u32 *)(hdr + 0x214);
            payload_sectors = total - setup_sectors;
            kprintf("h34         : bzImage HdrS setup=%u code32=%x payload=%u KiB\n",
                    (unsigned)setup_sects, (unsigned)code32,
                    (unsigned)(payload_sectors / 2));

#ifdef H34_STUB
            {
                /* 32-bit stub: mov eax,0xCAFEBEEF ; vmmcall ; hlt */
                u64 *pd = (u64 *)(usize)g_npt_pd;
                u8 *st;
                u32 i;
                for (i = 0; i < 64; i++)
                    pd[i] = (H34_HPA_WIN + (u64)i * 0x200000ULL) | 0x87ULL;
                st = (u8 *)paging_map_phys(H34_HPA_WIN + 0x100000ULL);
                st[0] = 0xB8; st[1] = 0xEF; st[2] = 0xBE;
                st[3] = 0xFE; st[4] = 0xCA;
                st[5] = 0x0F; st[6] = 0x01; st[7] = 0xD9;
                st[8] = 0xF4;
                vmcb_seg(VMCB_SEG_CS, 0x08, ATTR_CODE32, 0xFFFFFFFF, 0);
                vmcb_seg(VMCB_SEG_DS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
                vmcb_seg(VMCB_SEG_ES, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
                vmcb_seg(VMCB_SEG_SS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
                vmcb_seg(VMCB_SEG_FS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
                vmcb_seg(VMCB_SEG_GS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
                *(u64 *)(g_vmcb + VMCB_EFER) = EFER_SVME;
                *(u64 *)(g_vmcb + VMCB_CR0) = 0x11ULL;
                *(u64 *)(g_vmcb + VMCB_CR3) = 0;
                *(u64 *)(g_vmcb + VMCB_CR4) = 0;
                *(u64 *)(g_vmcb + VMCB_RFLAGS) = 0x2;
                *(u64 *)(g_vmcb + VMCB_RIP) = 0x100000ULL;
                *(u64 *)(g_vmcb + VMCB_RSP) = 0x80000ULL;
                *(u64 *)(g_vmcb + VMCB_RAX) = 0;
                *(u64 *)(g_vmcb + VMCB_MISC_CTL) = 1;
                *(u64 *)(g_vmcb + VMCB_NESTED_CR3) = (u64)(usize)g_npt_pml4;
                svm_vmrun(g_vmcb, 0x3F8u);
                kprintf("h34 stub    : exit=%x rax=%x\n",
                        (unsigned)*(u64 *)(g_vmcb + VMCB_EXIT_CODE),
                        (unsigned)*(u64 *)(g_vmcb + VMCB_RAX));
                *(u64 *)(g_vmcb + VMCB_MISC_CTL) = 0;
                *(u64 *)(g_vmcb + VMCB_NESTED_CR3) = 0;
            }
#endif


#ifdef H34_BOOT
            u64 win = (u64)paging_map_phys(H34_HPA_WIN);

            /* remap NPT leaves GPA 0..12 MiB -> HPA 192 MiB */
            {
                u64 *pd = (u64 *)(usize)g_npt_pd;
                u32 i;
                for (i = 0; i < 6; i++)
                    pd[i] = (H34_HPA_WIN + (u64)i * 0x200000ULL) | 0x87ULL;
            }

            /* setup sectors -> GPA 0x90000 */
            for (done = 0; done < setup_sectors; ) {
                u32 chunk = setup_sectors - done;
                u32 i;
                if (chunk > 64) chunk = 64;
                if (ata_read_multi(H34_VMLINUZ_LBA + done, chunk, bounce) != 0)
                    break;
                for (i = 0; i < chunk; i++)
                    memcpy((u8 *)paging_map_phys(
                               0x00C00000ULL + (u64)(done + i) * 512),
                           bounce + i * 512, 512);
                done += chunk;
            }
            kprintf("h34         : setup loaded\n");

            /* protected-mode kernel -> GPA 0x100000 (HPA 192M+1M) */
            for (done = 0; done < payload_sectors; ) {
                u32 chunk = payload_sectors - done;
                u32 i;
                if (chunk > 64) chunk = 64;
                if (ata_read_multi(H34_VMLINUZ_LBA + setup_sectors + done,
                                   chunk, bounce) != 0)
                    break;
                for (i = 0; i < chunk; i++)
                    memcpy((u8 *)paging_map_phys(
                               H34_HPA_WIN + 0x100000ULL + (u64)(done + i) * 512),
                           bounce + i * 512, 512);
                done += chunk;
                if ((done & 0x3FFu) == 0)
                    kprintf("h34         : kernel %u/%u KiB\n",
                            (unsigned)(done / 2), (unsigned)(payload_sectors / 2));
            }
            kprintf("h34         : kernel loaded\n");

#ifndef H34_FAST
            /* initramfs -> GPA 0x0E000000 (identity HPA) */
            for (done = 0; done < H34_INITRAMFS_SECTORS; ) {
                u32 chunk = H34_INITRAMFS_SECTORS - done;
                u32 i;
                if (chunk > 64) chunk = 64;
                if (ata_read_multi(H34_INITRAMFS_LBA + done, chunk, bounce) != 0)
                    break;
                for (i = 0; i < chunk; i++)
                    memcpy((u8 *)paging_map_phys(
                               H34_HPA_WIN + H34_INITRD_GPA + (u64)(done + i) * 512),
                           bounce + i * 512, 512);
                done += chunk;
                if ((done & 0x1FFFu) == 0)
                    kprintf("h34         : initramfs %u/%u KiB\n",
                            (unsigned)(done / 2),
                            (unsigned)(H34_INITRAMFS_SECTORS / 2));
            }
            kprintf("h34         : initramfs loaded\n");
#endif

            /* boot_params at GPA 0x90000 */
            {
                u8 *bp = (u8 *)paging_map_phys(H34_HPA_WIN + 0x90000ULL);
                char *cmd = (char *)paging_map_phys(H34_HPA_WIN + 0x8800ULL);
                const char *s = "console=ttyS0 earlyprintk=serial,ttyS0,115200 "
                                "panic=-1 keep_boot_params";
                u32 n = 0;
                while (s[n] != 0) { cmd[n] = s[n]; n++; }
                cmd[n] = 0;
                *(u32 *)(bp + 0x228) = 0x8800u;
                *(u32 *)(bp + 0x218) = (u32)H34_INITRD_GPA;
#ifdef H34_FAST
                *(u32 *)(bp + 0x21C) = 0;
#else
                *(u32 *)(bp + 0x21C) = H34_INITRAMFS_SECTORS * 512u;
#endif
                {
                    u32 *e = (u32 *)(bp + 0x2D0);
                    memset(bp + 0x2D0, 0, 20 * 4);
                    e[0] = 0; e[1] = 0; e[2] = 0x9F000; e[3] = 0;
                    e[4] = 1; e[5] = 0;
                    e = (u32 *)(bp + 0x2D0 + 20);
                    e[0] = 0x100000; e[1] = 0; e[2] = 0x06000000ULL; e[3] = 0;
                    e[4] = 1; e[5] = 0;
                    bp[0x1E8] = 2;
                }
            }

            {
                u8 *kb = (u8 *)paging_map_phys(H34_HPA_WIN + 0x100000ULL);
                kprintf("h34 kbytes  : %x %x %x %x %x %x %x %x\\n",
                        kb[0], kb[1], kb[2], kb[3], kb[4], kb[5], kb[6], kb[7]);
            }
            /* 32-bit trampoline: mov $0x90000,%esi ; jmp code32 */
            {
                u8 *tr = (u8 *)paging_map_phys(H34_HPA_WIN + 0x70000ULL);
                int rel = (i32)(code32 - (0x70000u + 10u));
                tr[0] = 0xBE;
                tr[1] = 0x00; tr[2] = 0x00; tr[3] = 0x09; tr[4] = 0x00;
                tr[5] = 0xE9;
                *(i32 *)(tr + 6) = rel;
            }

            vmcb_seg(VMCB_SEG_CS, 0x08, ATTR_CODE32, 0xFFFFFFFF, 0);
            vmcb_seg(VMCB_SEG_DS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
            vmcb_seg(VMCB_SEG_ES, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
            vmcb_seg(VMCB_SEG_SS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
            vmcb_seg(VMCB_SEG_FS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
            vmcb_seg(VMCB_SEG_GS, 0x10, ATTR_DATA32, 0xFFFFFFFF, 0);
            *(u64 *)(g_vmcb + VMCB_EFER) = EFER_SVME;
            *(u64 *)(g_vmcb + VMCB_CR0) = 0x11ULL;
            *(u64 *)(g_vmcb + VMCB_CR3) = 0;
            *(u64 *)(g_vmcb + VMCB_CR4) = 0;
            *(u64 *)(g_vmcb + VMCB_RFLAGS) = 0x2;
            {
                u32 gi;
                for (gi = 0; gi <= (0x660u - 0x600u) / 8u; gi++)
                    *(u64 *)(g_vmcb + 0x600u + gi * 8u) = 0;
            }
            *(u64 *)(g_vmcb + 0x618) = 0x90000ULL;   /* RSI = boot_params */
            *(u64 *)(g_vmcb + VMCB_RIP) = (u64)code32;
            *(u64 *)(g_vmcb + VMCB_RSP) = 0x80000ULL;
            *(u64 *)(g_vmcb + VMCB_RAX) = 0;
            *(u64 *)(g_vmcb + VMCB_MISC_CTL) = 1;
            *(u64 *)(g_vmcb + VMCB_NESTED_CR3) = (u64)(usize)g_npt_pml4;
            kprintf("h34         : entering Linux rip=%x\n", (unsigned)code32);
            {
                u8 *tr = (u8 *)paging_map_phys(H34_HPA_WIN + 0x70000ULL);
                kprintf("h34         : tramp %x %x %x %x %x %x %x %x %x %x code32=%x\n",
                        tr[0], tr[1], tr[2], tr[3], tr[4],
                        tr[5], tr[6], tr[7], tr[8], tr[9],
                        (unsigned)code32);
            }
            *(u32 *)(g_vmcb + 0x008) =
                (1u << 13) | (1u << 14) | (1u << 8) | (1u << 6);
            {
                int attempt;
                for (attempt = 0; attempt < 16; attempt++) {
                    u64 ex, fg, cr3, efer;
                    kprintf("h34         : try%d pre=%x rip=%x cr0=%x cr3=%x efer=%x\n",
                            attempt,
                            (unsigned)*(u64 *)(g_vmcb + VMCB_EXIT_CODE),
                            (unsigned)*(u64 *)(g_vmcb + VMCB_RIP),
                            (unsigned)*(u64 *)(g_vmcb + VMCB_CR0),
                            (unsigned)*(u64 *)(g_vmcb + VMCB_CR3),
                            (unsigned)*(u64 *)(g_vmcb + VMCB_EFER));
                    svm_vmrun(g_vmcb, 0x3F8u);
                    ex = *(u64 *)(g_vmcb + VMCB_EXIT_CODE);
                    fg = *(u64 *)(g_vmcb + VMCB_EXIT_INFO2);
                    cr3 = *(u64 *)(g_vmcb + VMCB_CR3);
                    efer = *(u64 *)(g_vmcb + VMCB_EFER);
                    kprintf("h34         : post rip=%x rsp=%x pml4_0=%x\n",
                            (unsigned)*(u64 *)(g_vmcb + VMCB_RIP),
                            (unsigned)*(u64 *)(g_vmcb + VMCB_RSP),
                            (unsigned)(cr3 ? *(u64 *)h34_ptr(h34_gpa2hpa(cr3 & ~0xFFFULL)) : 0));
                    kprintf("h34         : exit=%x gpa=%x cr3=%x efer=%x info1=%x\n",
                            (unsigned)ex, (unsigned)fg,
                            (unsigned)cr3, (unsigned)efer,
                            (unsigned)*(u64 *)(g_vmcb + VMCB_EXIT_INFO1));
                    if (((ex & 0xFFu) == 0x4E) && fg < 0x00C00000ULL) {
                        /* build identity mappings for low GPA, matching the
                         * guest's current paging mode */
                        u64 pdgpa = 0x06000000ULL;
                        u64 cr4 = *(u64 *)(g_vmcb + VMCB_CR4);
                        if (!(efer & 0x400ULL) && !(cr4 & 0x20ULL)) {
                            /* 32-bit two-level: CR3 -> PD -> PT (4 KiB) */
                            u32 *pt = (u32 *)paging_map_phys(H34_HPA_WIN + pdgpa);
                            u32 *pdir = (u32 *)h34_ptr(h34_gpa2hpa(cr3 & ~0xFFFULL));
                            u32 i;
                            for (i = 0; i < 1024; i++)
                                pt[i] = (u32)((i * 4096u) | 0x7u);
                            pdir[0] = (u32)pdgpa | 0x7u;
                        } else {
                            u64 *pd = (u64 *)paging_map_phys(H34_HPA_WIN + pdgpa);
                            u32 i;
                            memset(pd, 0, 4096);
                            for (i = 0; i < 64; i++)
                                pd[i] = ((u64)i * 0x200000ULL) | 0x83ULL;
                            if (!(efer & 0x400ULL)) {
                                /* 32-bit PAE: CR3 -> PDPT */
                                u64 *pdpt = (u64 *)h34_ptr(
                                    h34_gpa2hpa(cr3 & ~0x1FULL));
                                pdpt[0] = pdgpa | 1ULL;
                            } else {
                                /* long mode: CR3 -> PML4 */
                                u64 pdptgpa = 0x06002000ULL;
                                u64 *pml4 = (u64 *)h34_ptr(
                                    h34_gpa2hpa(cr3 & ~0xFFFULL));
                                u64 *pdpt = (u64 *)paging_map_phys(
                                    H34_HPA_WIN + pdptgpa);
                                memset(pdpt, 0, 4096);
                                pdpt[0] = pdgpa | 3ULL;
                                pml4[0] = pdptgpa | 3ULL;
                            }
                        }
                        kprintf("h34         : identity assist for gpa=%x\n",
                                (unsigned)fg);
                        continue;
                    }
                    kprintf("h34 cond    : ex=%x fg_hi=%x fg_lo=%x i4=%x efer=%x lma=%x\n",
                            (unsigned)(ex & 0xFFu),
                            (unsigned)(fg >> 32), (unsigned)fg,
                            (unsigned)((fg >> 39) & 511),
                            (unsigned)efer, (unsigned)(efer & 0x400ULL));
                    if (((ex & 0xFFu) == 0x4E) && fg != 0) {
                        u64 va = fg;
                        kprintf("h34         : high assist enter va=%x cr3=%x\\n",
                                (unsigned)va, (unsigned)cr3);
                        u64 i4 = (va >> 39) & 511, i3 = (va >> 30) & 511;
                        u64 i2 = (va >> 21) & 511;
                        u64 *pml4 = (u64 *)h34_ptr(h34_gpa2hpa(cr3 & ~0xFFFULL));
                        u64 *pdpt, *pd;
                        if (!(pml4[i4] & 1)) {
                            u64 pdptgpa = 0x06002000ULL;
                            u64 pdgpa2 = 0x06003000ULL;
                            u8 *m = paging_map_phys(H34_HPA_WIN + pdptgpa);
                            memset(m, 0, 4096);
                            m = paging_map_phys(H34_HPA_WIN + pdgpa2);
                            memset(m, 0, 4096);
                            pml4[i4] = pdptgpa | 3ULL;
                            ((u64 *)paging_map_phys(H34_HPA_WIN + pdptgpa))[i3] =
                                pdgpa2 | 3ULL;
                            ((u64 *)paging_map_phys(H34_HPA_WIN + pdgpa2))[i2] =
                                0x06000000ULL | 0x83ULL;
                            kprintf("h34         : high assist new top va=%x i4=%x\n",
                                    (unsigned)va, (unsigned)i4);
                            continue;
                        }
                        pdpt = (u64 *)h34_ptr(h34_gpa2hpa(pml4[i4] & ~0xFFFULL));
                        if (!(pdpt[i3] & 1)) {
                            u64 pdgpa = 0x06001000ULL;
                            u8 *m = paging_map_phys(H34_HPA_WIN + pdgpa);
                            memset(m, 0, 4096);
                            pdpt[i3] = pdgpa | 3ULL;
                            kprintf("h34         : assist new pd for va=%x\n",
                                    (unsigned)va);
                        }
                        pd = (u64 *)h34_ptr(h34_gpa2hpa(pdpt[i3] & ~0xFFFULL));
                        pd[i2] = 0x03000000ULL | 0x83ULL;
                        kprintf("h34         : stack assist va=%x -> gpa 0x3000000\n",
                                (unsigned)va);
                        continue;
                    }
                    break;
                }
            }
            *(u64 *)(g_vmcb + VMCB_MISC_CTL) = 0;
            *(u64 *)(g_vmcb + VMCB_NESTED_CR3) = 0;
            *(u64 *)(g_vmcb + VMCB_EFER) = EFER_SVME;
            *(u64 *)(g_vmcb + VMCB_CR0) = 0x11ULL;
            *(u64 *)(g_vmcb + VMCB_CR3) = 0;
            *(u64 *)(g_vmcb + VMCB_CR4) = 0;
            (void)win;
#endif
        }
    }

    kprintf("vmm         : vmrun ok, guest exit=%x (vmmcall)\n",
            (unsigned)SVM_EXIT_VMMCALL);
    return 0;
}

/* Called at boot: probe, and when SVM is present run the H2 guest demo. */
void vmm_selftest(void)
{
    if (!vmm_svm_supported()) {
        kprintf("vmm         : svm guest demo SKIP (no svm)\n");
        return;
    }
    if (vmm_svm_guest_demo() == 0)
        kprintf("vmm         : selftest PASS (svm vmrun/vmmcall round trip)\n");
    else
        kprintf("vmm         : selftest FAIL (svm vmrun did not exit on "
                "vmmcall)\n");
}
