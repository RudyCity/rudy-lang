/* IDT installation and interrupt dispatch. */
#include "rudyos.h"
#include "task.h"
#include "proc.h"
#include "paging.h"

typedef struct {
    u16 lo;
    u16 sel;
    u8  ist;
    u8  flags;
    u16 mid;
    u32 hi;
    u32 zero;
} __attribute__((packed)) IdtEntry;

typedef struct {
    u16 limit;
    u64 base;
} __attribute__((packed)) IdtPtr;

static IdtEntry idt[256];
static IdtPtr idtp;

extern void isr0(void);  extern void isr1(void);  extern void isr2(void);
extern void isr3(void);  extern void isr4(void);  extern void isr5(void);
extern void isr6(void);  extern void isr7(void);  extern void isr8(void);
extern void isr9(void);  extern void isr10(void); extern void isr11(void);
extern void isr12(void); extern void isr13(void); extern void isr14(void);
extern void isr15(void); extern void isr16(void); extern void isr17(void);
extern void isr18(void); extern void isr19(void); extern void isr20(void);
extern void isr21(void); extern void isr22(void); extern void isr23(void);
extern void isr24(void); extern void isr25(void); extern void isr26(void);
extern void isr27(void); extern void isr28(void); extern void isr29(void);
extern void isr30(void); extern void isr31(void); extern void isr32(void);
extern void isr33(void); extern void isr34(void); extern void isr35(void);
extern void isr36(void); extern void isr37(void); extern void isr38(void);
extern void isr39(void); extern void isr40(void); extern void isr41(void);
extern void isr42(void); extern void isr43(void); extern void isr44(void);
extern void isr45(void); extern void isr46(void); extern void isr47(void);
extern void isr128(void);
extern u64 g_user_kernel_rsp;
extern u64 g_user_kernel_rip;
extern volatile u64 g_user_exit_code;

static void *const stubs[48] = {
    isr0,  isr1,  isr2,  isr3,  isr4,  isr5,  isr6,  isr7,
    isr8,  isr9,  isr10, isr11, isr12, isr13, isr14, isr15,
    isr16, isr17, isr18, isr19, isr20, isr21, isr22, isr23,
    isr24, isr25, isr26, isr27, isr28, isr29, isr30, isr31,
    isr32, isr33, isr34, isr35, isr36, isr37, isr38, isr39,
    isr40, isr41, isr42, isr43, isr44, isr45, isr46, isr47
};

void idt_set_gate(int vec, void *fn, u8 dpl)
{
    u64 addr = (u64)(usize)fn;
    idt[vec].lo = (u16)(addr & 0xFFFF);
    idt[vec].sel = 0x08;
    idt[vec].ist = 0;
    idt[vec].flags = (u8)(0x8E | ((dpl & 3) << 5));
    idt[vec].mid = (u16)((addr >> 16) & 0xFFFF);
    idt[vec].hi = (u32)(addr >> 32);
    idt[vec].zero = 0;
}

void idt_init(void)
{
    int i;
    memset(idt, 0, sizeof(idt));
    for (i = 0; i < 48; i++) {
        u64 addr = (u64)(usize)stubs[i];
        idt[i].lo = (u16)(addr & 0xFFFF);
        idt[i].sel = 0x08;
        idt[i].ist = 0;
        idt[i].flags = 0x8E;
        idt[i].mid = (u16)((addr >> 16) & 0xFFFF);
        idt[i].hi = (u32)(addr >> 32);
    }
    idt_set_gate(0x80, (void *)isr128, 3);   /* syscall gate, callable from ring 3 */
    idtp.limit = (u16)(sizeof(idt) - 1);
    idtp.base = (u64)(usize)&idt[0];
    __asm__ volatile("lidt %0" :: "m"(idtp));
}

extern void timer_irq(void);
extern void kbd_irq(void);

void isr_handler(Regs *r)
{
    if (r->vec == 0x80) {
        syscall_dispatch(r);
        return;
    }
    if (r->vec < 32) {
        /* A fault raised in ring 3 is a user-program bug, not a kernel bug:
         * report it and kill that process (v0.4). The parent reaps the exit
         * status through wait4/proc_wait. */
        if ((r->cs & 3) == 3) {
            u64 cr2;
            __asm__ volatile("mov %%cr2, %0" : "=r"(cr2));
            kprintf("[user] fault vec=%u err=%x rip=%p addr=%p cs=%x cr3=%x -- killing task\n",
                    (unsigned)r->vec, (unsigned)r->err,
                    (void *)(usize)r->rip, (void *)(usize)cr2, (unsigned)r->cs,
                    (unsigned)paging_space_current());
            g_user_exit_code = 128u + (u64)r->vec;
            proc_exit_current((int)(128u + (u64)r->vec));
        }
        kprintf("\n!! CPU exception %u err=%x rip=%p cs=%x\n",
                (unsigned)r->vec, (unsigned)r->err, (void *)(usize)r->rip, (unsigned)r->cs);
        panic("unhandled CPU exception");
    }
    if (r->vec == 32) {
        timer_irq();
        pic_eoi(0);
    } else if (r->vec == 33) {
        kbd_irq();
        pic_eoi(1);
    } else if (r->vec == 44) {
        mouse_irq();
        pic_eoi(12);
    } else if (r->vec >= 40) {
        pic_eoi((int)r->vec - 40 + 8);
    }
    (void)r;
}
