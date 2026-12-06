/* Text console on the framebuffer, mirrored to the serial port. */
#include "rudyos.h"

static int cols = 0, rows = 0;
static int cx = 0, cy = 0;
static u32 fg = 0xE6EDF3, bg = 0x0B0E14;
static int console_ready = 0;

void console_set_color(u32 f, u32 b)
{
    fg = f;
    bg = b;
}

int console_cols(void) { return cols; }
int console_rows(void) { return rows; }

void console_init(void)
{
    cols = (int)(g_gfx.w / 8);
    rows = (int)(g_gfx.h / 16);
    cx = cy = 0;
    console_ready = 1;
    gfx_fill(0, 0, (int)g_gfx.w, (int)g_gfx.h, bg);
}

void console_clear(void)
{
    if (!console_ready) return;
    gfx_fill(0, 0, (int)g_gfx.w, (int)g_gfx.h, bg);
    cx = cy = 0;
}

static void scroll(void)
{
    u32 line = 16;
    usize bytes = (usize)(g_gfx.pitch) * (g_gfx.h - line);
    memmove((void *)g_gfx.fb, (void *)((u8 *)g_gfx.fb + (usize)g_gfx.pitch * line), bytes);
    gfx_fill(0, (int)g_gfx.h - 16, (int)g_gfx.w, 16, bg);
    cy = rows - 1;
}

void console_putc(char c)
{
    if (!console_ready) return;
    if (gui_active()) return;   /* the desktop owns the framebuffer */
    if (c == '\n') {
        cx = 0;
        cy++;
    } else if (c == '\r') {
        cx = 0;
    } else if (c == '\b') {
        if (cx > 0) {
            cx--;
            gfx_fill(cx * 8, cy * 16, 8, 16, bg);
        }
    } else if (c == '\t') {
        cx = (cx + 4) & ~3;
    } else {
        gfx_char(cx * 8, cy * 16, (unsigned char)c, fg, bg);
        cx++;
        if (cx >= cols) { cx = 0; cy++; }
    }
    if (cy >= rows) scroll();
}

void console_puts(const char *s)
{
    while (*s) {
        if (*s == '\n') console_putc('\r');
        console_putc(*s++);
    }
}

void kprintf(const char *fmt, ...)
{
    char buf[1024];
    __builtin_va_list ap;
    __builtin_va_start(ap, fmt);
    kvsnprintf(buf, sizeof(buf), fmt, ap);
    __builtin_va_end(ap);
    console_puts(buf);
    serial_puts(buf);

    /* feed the graphical console one line at a time */
    {
        char line[200];
        int i = 0;
        const char *p = buf;
        while (*p) {
            if (*p == '\n' || *p == '\r') {
                if (i) { line[i] = 0; gui_log_line(line); i = 0; }
            } else if (i < (int)sizeof(line) - 1) {
                line[i++] = *p;
            } else {
                line[i] = 0;
                gui_log_line(line);
                i = 0;
            }
            p++;
        }
        if (i) { line[i] = 0; gui_log_line(line); }
    }
}
