/* Port I/O and CPU helpers. */
#include "rudyos.h"

void outb(u16 port, u8 val)
{
    __asm__ volatile("outb %0, %1" :: "a"(val), "Nd"(port));
}

void outw(u16 port, u16 val)
{
    __asm__ volatile("outw %0, %1" :: "a"(val), "Nd"(port));
}

void outl(u16 port, u32 val)
{
    __asm__ volatile("outl %0, %1" :: "a"(val), "Nd"(port));
}

u8 inb(u16 port)
{
    u8 r;
    __asm__ volatile("inb %1, %0" : "=a"(r) : "Nd"(port));
    return r;
}

u16 inw(u16 port)
{
    u16 r;
    __asm__ volatile("inw %1, %0" : "=a"(r) : "Nd"(port));
    return r;
}

u32 inl(u16 port)
{
    u32 r;
    __asm__ volatile("inl %1, %0" : "=a"(r) : "Nd"(port));
    return r;
}

void io_wait(void)
{
    outb(0x80, 0);
}

void hlt_loop(void)
{
    for (;;) __asm__ volatile("cli; hlt");
}

void reboot(void)
{
    /* 8042 keyboard controller pulse reset line */
    while (inb(0x64) & 0x02) {}
    outb(0x64, 0xFE);
    for (;;) __asm__ volatile("cli; hlt");
}

void shutdown(void)
{
    /* QEMU / ACPI PM1a control: SLP_TYP=5 (soft off), SLP_EN */
    outw(0x604, 0x2000);
    /* Bochs/QEMU alternative ports */
    outw(0xB004, 0x2000);
    outw(0x4004, 0x3400);
    for (;;) __asm__ volatile("cli; hlt");
}
