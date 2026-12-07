/* GDT with kernel/user selectors and a 64-bit TSS for ring-3 stacks. */
#include "rudyos.h"

typedef struct {
    u16 limit_lo;
    u16 base_lo;
    u8  base_mid;
    u8  access;
    u8  flags;
    u8  base_hi;
} __attribute__((packed)) GdtEntry;

typedef struct {
    u16 limit;
    u64 base;
} __attribute__((packed)) GdtPtr;

/* 64-bit Task State Segment (104 bytes). */
typedef struct {
    u32 reserved0;
    u64 rsp0;
    u64 rsp1;
    u64 rsp2;
    u64 reserved1;
    u64 ist[7];
    u64 reserved2;
    u16 reserved3;
    u16 iomap_base;
} __attribute__((packed)) Tss;

extern void gdt_load(void *ptr);
void syscall_init(void);

static GdtEntry g_gdt[7];          /* null, kcode, kdata, ucode, udata, tss, tss-hi */
static GdtPtr g_gdtp;
static Tss g_tss;
static u8 g_syscall_stack[16384] __attribute__((aligned(16)));

/* Kernel stack used by SYSCALL, interrupts from ring 3 and the TSS. */
u64 g_kernel_rsp0;

void tss_init(void);
void gdt_init(void);

void gdt_init(void)
{
    GdtEntry *g = g_gdt;

    g[0].limit_lo = 0; g[0].base_lo = 0; g[0].base_mid = 0;
    g[0].access = 0;   g[0].flags = 0;   g[0].base_hi = 0;

    /* 0x08: 64-bit kernel code, DPL 0 */
    g[1].limit_lo = 0xFFFF; g[1].base_lo = 0; g[1].base_mid = 0;
    g[1].access = 0x9A;     g[1].flags = 0xAF; g[1].base_hi = 0;

    /* 0x10: kernel data, DPL 0 */
    g[2].limit_lo = 0xFFFF; g[2].base_lo = 0; g[2].base_mid = 0;
    g[2].access = 0x92;     g[2].flags = 0xCF; g[2].base_hi = 0;

    /* 0x18: 64-bit user code, DPL 3 */
    g[3].limit_lo = 0xFFFF; g[3].base_lo = 0; g[3].base_mid = 0;
    g[3].access = 0xFA;     g[3].flags = 0xAF; g[3].base_hi = 0;

    /* 0x20: user data, DPL 3 */
    g[4].limit_lo = 0xFFFF; g[4].base_lo = 0; g[4].base_mid = 0;
    g[4].access = 0xF2;     g[4].flags = 0xCF; g[4].base_hi = 0;

    /* 0x28/0x30: TSS descriptor, filled by tss_init() */
    g[5].limit_lo = 0; g[5].base_lo = 0; g[5].base_mid = 0;
    g[5].access = 0;   g[5].flags = 0;   g[5].base_hi = 0;
    g[6].limit_lo = 0; g[6].base_lo = 0; g[6].base_mid = 0;
    g[6].access = 0;   g[6].flags = 0;   g[6].base_hi = 0;

    g_gdtp.limit = (u16)(sizeof(g_gdt) - 1);
    g_gdtp.base = (u64)(usize)&g_gdt[0];
    gdt_load(&g_gdtp);
}

void tss_init(void)
{
    memset(&g_tss, 0, sizeof(g_tss));
    g_tss.rsp0 = (u64)(usize)&g_syscall_stack[sizeof(g_syscall_stack) - 16];
    g_kernel_rsp0 = g_tss.rsp0;
    g_tss.iomap_base = (u16)sizeof(Tss);

    u64 base = (u64)(usize)&g_tss;
    u32 limit = (u32)(sizeof(Tss) - 1);

    /* low descriptor: limit 15:0, base 15:0, base 23:16, type, flags, base 31:24 */
    g_gdt[5].limit_lo = (u16)(limit & 0xFFFF);
    g_gdt[5].base_lo = (u16)(base & 0xFFFF);
    g_gdt[5].base_mid = (u8)((base >> 16) & 0xFF);
    g_gdt[5].access = 0x89;             /* present, type 9 = 64-bit TSS (available) */
    g_gdt[5].flags = (u8)((limit >> 16) & 0x0F);
    g_gdt[5].base_hi = (u8)((base >> 24) & 0xFF);

    /* high descriptor: base 63:32 */
    g_gdt[6].limit_lo = (u16)((base >> 32) & 0xFFFF);
    g_gdt[6].base_lo = (u16)((base >> 48) & 0xFFFF);
    g_gdt[6].base_mid = 0;
    g_gdt[6].access = 0;
    g_gdt[6].flags = 0;
    g_gdt[6].base_hi = 0;

    g_gdtp.limit = (u16)(sizeof(g_gdt) - 1);
    gdt_load(&g_gdtp);

    __asm__ volatile(
        "movw $0x28, %%ax\n"
        "ltr %%ax\n"
        :
        :
        : "rax", "memory");
}

void interrupts_enable(void) { __asm__ volatile("sti"); }
void interrupts_disable(void) { __asm__ volatile("cli"); }

/* v0.4: each user task gets its own kernel stack for SYSCALL/interrupt entry.
 * g_kernel_rsp0 is what kernel/syscall_entry.S loads, g_tss.rsp0 is what the
 * CPU loads on a ring-3 -> ring-0 interrupt. */
void tss_set_kernel_stack(u64 rsp0)
{
    if (rsp0 == 0) rsp0 = tss_default_stack();
    g_tss.rsp0 = rsp0;
    g_kernel_rsp0 = rsp0;
}

u64 tss_default_stack(void)
{
    return (u64)(usize)&g_syscall_stack[sizeof(g_syscall_stack) - 16];
}
