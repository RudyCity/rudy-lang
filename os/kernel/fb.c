/* Framebuffer graphics primitives. */
#include "rudyos.h"

Gfx g_gfx;

u32 rgb(u8 r, u8 g, u8 b)
{
    return ((u32)r << 16) | ((u32)g << 8) | (u32)b;
}

u32 gfx_blend(u32 a, u32 b, int t)
{
    int ar = (a >> 16) & 0xFF, ag = (a >> 8) & 0xFF, ab = a & 0xFF;
    int br = (b >> 16) & 0xFF, bg = (b >> 8) & 0xFF, bb = b & 0xFF;
    int r = ar + ((br - ar) * t) / 255;
    int g = ag + ((bg - ag) * t) / 255;
    int bl = ab + ((bb - ab) * t) / 255;
    return rgb((u8)r, (u8)g, (u8)bl);
}

void gfx_init(BootInfo *bi)
{
    g_gfx.fb = (volatile u32 *)(usize)bi->fb_addr;
    g_gfx.w = bi->fb_width;
    g_gfx.h = bi->fb_height;
    g_gfx.pitch = bi->fb_pitch;
    g_gfx.font_addr = bi->font_addr;
    g_gfx.font_rows = bi->font_rows ? bi->font_rows : 16;
}

void gfx_pixel(int x, int y, u32 c)
{
    if (x < 0 || y < 0 || (u32)x >= g_gfx.w || (u32)y >= g_gfx.h) return;
    g_gfx.fb[(u32)y * (g_gfx.pitch / 4) + (u32)x] = c;
}

void gfx_fill(int x, int y, int w, int h, u32 c)
{
    int i, j;
    if (w <= 0 || h <= 0) return;
    int x0 = x < 0 ? 0 : x;
    int y0 = y < 0 ? 0 : y;
    int x1 = x + w; if (x1 > (int)g_gfx.w) x1 = (int)g_gfx.w;
    int y1 = y + h; if (y1 > (int)g_gfx.h) y1 = (int)g_gfx.h;
    for (j = y0; j < y1; j++) {
        volatile u32 *row = g_gfx.fb + (u32)j * (g_gfx.pitch / 4);
        for (i = x0; i < x1; i++) row[i] = c;
    }
}

void gfx_rect(int x, int y, int w, int h, u32 c)
{
    gfx_hline(x, y, w, c);
    gfx_hline(x, y + h - 1, w, c);
    gfx_vline(x, y, h, c);
    gfx_vline(x + w - 1, y, h, c);
}

void gfx_hline(int x, int y, int w, u32 c)
{
    gfx_fill(x, y, w, 1, c);
}

void gfx_vline(int x, int y, int h, u32 c)
{
    gfx_fill(x, y, 1, h, c);
}

void gfx_gradient(int x, int y, int w, int h, u32 top, u32 bottom)
{
    int j;
    for (j = 0; j < h; j++) {
        u32 c = gfx_blend(top, bottom, h > 1 ? (j * 255) / (h - 1) : 0);
        gfx_fill(x, y + j, w, 1, c);
    }
}

/* 8x16 font from the VGA BIOS ROM (or a fallback 8x8 block). */
static const u8 *font_glyph(unsigned char ch)
{
    if (g_gfx.font_addr) {
        return (const u8 *)(usize)(g_gfx.font_addr + (u32)ch * 16);
    }
    return NULL;
}

void gfx_char(int x, int y, unsigned char ch, u32 fg, u32 bg)
{
    const u8 *g = font_glyph(ch);
    int row, col;
    if (!g) {
        gfx_fill(x, y, 8, 16, fg);
        return;
    }
    if (bg != 0xFFFFFFFFu) gfx_fill(x, y, 8, 16, bg);
    for (row = 0; row < 16; row++) {
        u8 bits = g[row];
        if (!bits) continue;
        for (col = 0; col < 8; col++) {
            if (bits & (0x80 >> col)) gfx_pixel(x + col, y + row, fg);
        }
    }
}

void gfx_text(int x, int y, const char *s, u32 fg, u32 bg)
{
    while (*s) {
        gfx_char(x, y, (unsigned char)*s, fg, bg);
        x += 8;
        s++;
    }
}
