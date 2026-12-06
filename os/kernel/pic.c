/* 8259 PIC remap and mask helpers. */
#include "rudyos.h"

void outb(u16 port, u8 val);
u8 inb(u16 port);
void io_wait(void);

void pic_eoi(int irq)
{
    if (irq >= 8) outb(0xA0, 0x20);
    outb(0x20, 0x20);
}

void pic_mask_all(void)
{
    outb(0x21, 0xFF);
    outb(0xA1, 0xFF);
}

void irq_mask(u8 irq)
{
    u16 port = (irq < 8) ? 0x21 : 0xA1;
    u8 bit = (u8)(1u << (irq & 7));
    outb(port, (u8)(inb(port) | bit));
}

void irq_unmask(u8 irq)
{
    u16 port = (irq < 8) ? 0x21 : 0xA1;
    u8 bit = (u8)(1u << (irq & 7));
    outb(port, (u8)(inb(port) & ~bit));
}

void pic_init(void)
{
    outb(0x20, 0x11); io_wait();
    outb(0xA0, 0x11); io_wait();
    outb(0x21, 0x20); io_wait();
    outb(0xA1, 0x28); io_wait();
    outb(0x21, 0x04); io_wait();
    outb(0xA1, 0x02); io_wait();
    outb(0x21, 0x01); io_wait();
    outb(0xA1, 0x01); io_wait();

    pic_mask_all();
    irq_unmask(0);   /* PIT */
    irq_unmask(1);   /* keyboard */
    irq_unmask(2);   /* cascade */
    irq_unmask(12);  /* PS/2 mouse */
}
