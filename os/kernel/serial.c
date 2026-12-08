/* COM1 serial console. */
#include "rudyos.h"

void outb(u16 port, u8 val);
u8 inb(u16 port);

#define COM1 0x3F8

void serial_init(void)
{
    outb(COM1 + 1, 0x00);   /* disable interrupts */
    outb(COM1 + 3, 0x80);   /* DLAB */
    outb(COM1 + 0, 0x01);   /* divisor low: 115200 */
    outb(COM1 + 1, 0x00);
    outb(COM1 + 3, 0x03);   /* 8N1 */
    outb(COM1 + 2, 0xC7);   /* FIFO enable, clear */
    outb(COM1 + 4, 0x0B);   /* IRQs off, RTS/DSR */
}

static int tx_ready(void)
{
    return (inb(COM1 + 5) & 0x20) != 0;
}

void serial_putc(char c)
{
    /* Wait for the transmit holding register to drain. A bounded spin dropped
     * characters on nested KVM (LSR polling is slow there); the UART always
     * becomes ready, so wait without a hard cap. */
    while (!tx_ready()) { }
    outb(COM1, (u8)c);
}

void serial_puts(const char *s)
{
    while (*s) {
        if (*s == '\n') serial_putc('\r');
        serial_putc(*s++);
    }
}
