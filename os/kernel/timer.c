/* PIT timer at 100 Hz. */
#include "rudyos.h"

void outb(u16 port, u8 val);

static volatile u64 g_ticks = 0;
static u32 g_hz = 100;

void timer_init(u32 hz)
{
    g_hz = hz ? hz : 100;
    u32 divisor = 1193182u / g_hz;
    outb(0x43, 0x36);
    outb(0x40, (u8)(divisor & 0xFF));
    outb(0x40, (u8)((divisor >> 8) & 0xFF));
}

void timer_irq(void)
{
    g_ticks++;
}

u64 timer_ticks(void) { return g_ticks; }

u64 timer_ms(void)
{
    return (g_ticks * 1000u) / g_hz;
}

void timer_sleep_ms(u64 ms)
{
    u64 target = timer_ms() + ms;
    while (timer_ms() < target) __asm__ volatile("hlt");
}
