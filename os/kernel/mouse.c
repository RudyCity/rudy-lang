/* PS/2 mouse driver. */
#include "rudyos.h"

u8 inb(u16 port);
void outb(u16 port, u8 val);

static u8 packet[3];
static int phase = 0;
static int g_x = 640, g_y = 400;
static u8 g_buttons = 0;
static int g_ready = 0;

static void mouse_wait_write(void)
{
    int i;
    for (i = 0; i < 100000; i++) {
        if (!(inb(0x64) & 0x02)) return;
    }
}

static void mouse_wait_read(void)
{
    int i;
    for (i = 0; i < 100000; i++) {
        if (inb(0x64) & 0x01) return;
    }
}

static void aux_write(u8 val)
{
    mouse_wait_write();
    outb(0x64, 0xD4);
    mouse_wait_write();
    outb(0x60, val);
}

static u8 aux_read(void)
{
    mouse_wait_read();
    return inb(0x60);
}

int mouse_init(void)
{
    /* enable the auxiliary PS/2 port */
    mouse_wait_write();
    outb(0x64, 0xA8);

    /* enable IRQ12 in the controller command byte */
    mouse_wait_write();
    outb(0x64, 0x20);
    mouse_wait_read();
    u8 status = inb(0x60);
    status |= 0x02;   /* IRQ12 */
    status &= (u8)~0x20; /* enable aux clock */
    mouse_wait_write();
    outb(0x64, 0x60);
    mouse_wait_write();
    outb(0x60, status);

    aux_write(0xF6);   /* set defaults */
    aux_read();
    aux_write(0xF4);   /* enable reporting */
    aux_read();

    g_ready = 1;
    return 1;
}

void mouse_irq(void)
{
    u8 data = inb(0x60);
    packet[phase++] = data;
    if (phase < 3) return;
    phase = 0;
    if (!(packet[0] & 0x08)) return; /* alignment check */

    int dx = (int)(i8)packet[1];
    int dy = (int)(i8)packet[2];
    g_buttons = (u8)(packet[0] & 0x07);

    g_x += dx;
    g_y -= dy;
    if (g_x < 0) g_x = 0;
    if (g_y < 0) g_y = 0;
    if (g_x > (int)g_gfx.w - 1) g_x = (int)g_gfx.w - 1;
    if (g_y > (int)g_gfx.h - 1) g_y = (int)g_gfx.h - 1;
}

void mouse_get(int *x, int *y, u8 *buttons)
{
    *x = g_x;
    *y = g_y;
    *buttons = g_buttons;
}

int mouse_ready(void) { return g_ready; }
