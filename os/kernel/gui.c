/* Framebuffer desktop: status dashboard, log console, mouse cursor. */
#include "rudyos.h"
#include "ramfs.h"

#define BG_TOP     0x0B0E14
#define BG_BOT     0x101A2A
#define PANEL      0x121A27
#define PANEL_HI   0x182233
#define LINE       0x1F2937
#define TEXT       0xE6EDF3
#define MUTED      0x8B98A9
#define ACCENT     0x37D67A
#define ACCENT2    0x58A6FF
#define WARN       0xF0B429

#define LOG_LINES 12

static int active = 0;
static int inited = 0;

/* rolling log shown in the console panel */
#define LOGRING 160
#define LOGW 118
static char logring[LOGRING][LOGW];
static int log_head = 0, log_count = 0;

static char input[200];
static int input_len = 0;

static u32 last_draw_ms = 0;
static int last_mx = -1, last_my = -1;

int gui_active(void) { return active; }

void gui_log_line(const char *line)
{
    int i = 0;
    while (line[i] && i < LOGW - 1) {
        logring[log_head][i] = line[i];
        i++;
    }
    logring[log_head][i] = 0;
    log_head = (log_head + 1) % LOGRING;
    if (log_count < LOGRING) log_count++;
}

/* ------------------------------ drawing ------------------------------ */

static void text2(int x, int y, const char *s, u32 fg, u32 bg)
{
    while (*s) {
        int row, col;
        const u8 *g = (const u8 *)(usize)(g_gfx.font_addr + (u32)((u8)*s) * 16);
        gfx_fill(x, y, 16, 32, bg);
        for (row = 0; row < 16; row++) {
            u8 bits = g[row];
            if (!bits) continue;
            for (col = 0; col < 8; col++) {
                if (bits & (0x80 >> col)) gfx_fill(x + col * 2, y + row * 2, 2, 2, fg);
            }
        }
        x += 16;
        s++;
    }
}

static int text_width2(const char *s)
{
    return (int)strlen(s) * 16;
}

static void panel(int x, int y, int w, int h, const char *title)
{
    gfx_fill(x, y, w, h, PANEL);
    gfx_rect(x, y, w, h, LINE);
    gfx_hline(x + 1, y + 1, w - 2, PANEL_HI);
    if (title) gfx_text(x + 16, y + 14, title, MUTED, PANEL);
}

static void kv_row(int x, int y, int w, const char *k, const char *v, u32 vcol)
{
    gfx_text(x, y, k, MUTED, PANEL);
    int vw = (int)strlen(v) * 8;
    gfx_text(x + w - vw, y, v, vcol, PANEL);
}

static void bar(int x, int y, int w, int h, int pct, u32 col)
{
    gfx_fill(x, y, w, h, 0x0B1018);
    gfx_rect(x, y, w, h, LINE);
    if (pct < 0) pct = 0;
    if (pct > 100) pct = 100;
    gfx_fill(x + 1, y + 1, (w - 2) * pct / 100, h - 2, col);
}

static void fmt_uptime(char *out, usize n)
{
    u64 s = timer_ms() / 1000;
    ksnprintf(out, n, "%u d %02u:%02u:%02u", (unsigned)(s / 86400),
              (unsigned)((s % 86400) / 3600), (unsigned)((s % 3600) / 60),
              (unsigned)(s % 60));
}

static void draw_cursor(int x, int y)
{
    static const u16 arrow[16] = {
        0x8000, 0xC000, 0xE000, 0xF000, 0xF800, 0xFC00, 0xFE00, 0xFF00,
        0xF800, 0xD800, 0x8C00, 0x0C00, 0x0600, 0x0600, 0x0000, 0x0000
    };
    int row, col;
    for (row = 0; row < 16; row++) {
        for (col = 0; col < 16; col++) {
            if (arrow[row] & (0x8000 >> col)) {
                gfx_pixel(x + col, y + row, 0xFFFFFF);
                gfx_pixel(x + col + 1, y + row, 0x000000);
            }
        }
    }
    gfx_pixel(x, y, 0x000000);
}

static void draw_desktop(void)
{
    int W = (int)g_gfx.w, H = (int)g_gfx.h;

    /* wallpaper */
    gfx_gradient(0, 0, W, H, 0x0A0D13, 0x101A2A);
    gfx_fill(0, 0, W, 72, 0x0D1420);
    gfx_hline(0, 71, W, LINE);

    /* brand */
    text2(32, 22, "Rudy", 0xE6EDF3, 0x0D1420);
    text2(32 + 4 * 16, 22, "OS", ACCENT, 0x0D1420);
    gfx_text(32 + 6 * 16 + 8, 26, "0.3.0  server kernel", MUTED, 0x0D1420);

    /* status pill */
    gfx_fill(W - 430, 24, 398, 28, 0x0F1622);
    gfx_rect(W - 430, 24, 398, 28, LINE);
    gfx_fill(W - 414, 34, 8, 8, ACCENT);
    gfx_text(W - 396, 30, "kernel online", TEXT, 0x0F1622);

    /* left column */
    int lx = 32, lw = (W - 96) * 55 / 100;
    int rx = lx + lw + 32, rw = W - rx - 32;

    /* system card */
    panel(lx, 96, lw, 210, "SYSTEM");
    char up[32];
    fmt_uptime(up, sizeof(up));
    text2(lx + 16, 140, up, TEXT, PANEL);
    gfx_text(lx + 16, 180, "uptime", MUTED, PANEL);
    kv_row(lx + 16, 210, lw - 32, "architecture", "x86_64 long mode", TEXT);
    kv_row(lx + 16, 228, lw - 32, "display", "1920x1080 @ 32bpp", TEXT);
    kv_row(lx + 16, 246, lw - 32, "timer", "PIT 100 Hz", TEXT);
    kv_row(lx + 16, 264, lw - 32, "interrupts", "IDT + PIC, SSE2 enabled", TEXT);

    /* memory + network cards side by side */
    int cw = (lw - 24) / 2;
    panel(lx, 322, cw, 210, "MEMORY");
    u64 used = mem_total_bytes() - mem_usable_bytes();
    (void)used;
    char memv[32];
    ksnprintf(memv, sizeof(memv), "%u MB", (unsigned)(mem_usable_bytes() / (1024 * 1024)));
    text2(lx + 16, 360, memv, TEXT, PANEL);
    gfx_text(lx + 16, 396, "usable E820 memory", MUTED, PANEL);
    int pct = 0;
    if (mem_total_bytes()) pct = (int)((mem_usable_bytes() * 100) / mem_total_bytes());
    bar(lx + 16, 424, cw - 32, 14, pct, ACCENT);
    kv_row(lx + 16, 460, cw - 32, "total RAM", "256 MB", TEXT);
    kv_row(lx + 16, 478, cw - 32, "paging", "identity 4 GiB", TEXT);

    panel(lx + cw + 24, 322, cw, 210, "NETWORK");
    kv_row(lx + cw + 40, 360, cw - 32, "eth0", "10.0.2.15/24", ACCENT);
    char macbuf[24] = "00:00:00:00:00:00";
    extern void net_mac_str(char *out);
    net_mac_str(macbuf);
    kv_row(lx + cw + 40, 378, cw - 32, "mac", macbuf, TEXT);
    char n1[32], n2[32];
    ksnprintf(n1, sizeof(n1), "%u", (unsigned)net_rx_packets());
    ksnprintf(n2, sizeof(n2), "%u", (unsigned)net_tx_packets());
    kv_row(lx + cw + 40, 396, cw - 32, "rx packets", n1, TEXT);
    kv_row(lx + cw + 40, 414, cw - 32, "tx packets", n2, TEXT);
    kv_row(lx + cw + 40, 432, cw - 32, "http served", "0", TEXT);
    kv_row(lx + cw + 40, 450, cw - 32, "listening", ":80", TEXT);

    /* services */
    panel(lx, 556, lw, H - 556 - 64, "SERVICES");
    const char *svc[5] = {"kernel", "framebuffer desktop", "e1000 network", "httpd :80",
                          "ring-3 userland"};
    int sy = 596;
    int i;
    for (i = 0; i < 5; i++) {
        gfx_fill(lx + 16, sy + 5, 8, 8, (i == 2 && !net_ready()) ? WARN : ACCENT);
        gfx_text(lx + 36, sy, svc[i], TEXT, PANEL);
        const char *st = "running";
        if (i == 2 && !net_ready()) st = "waiting";
        gfx_text(lx + lw - 16 - (int)strlen(st) * 8, sy, st, MUTED, PANEL);
        sy += 24;
    }
    {
        char appline[160];
        int apps = ramfs_count();
        ksnprintf(appline, sizeof(appline), "apps: %d in ramfs", apps);
        gfx_text(lx + 16, sy + 6, appline, MUTED, PANEL);
        gfx_text(lx + 16, sy + 24, "run /apps/hello executes a static Linux ELF at ring 3", MUTED, PANEL);
    }

    /* console panel on the right */
    panel(rx, 96, rw, H - 96 - 64, "CONSOLE");
    gfx_text(rx + 16, 130, "type commands, enter to run  (help)", MUTED, PANEL);
    gfx_hline(rx + 16, 152, rw - 32, LINE);

    /* bottom bar */
    gfx_fill(0, H - 48, W, 48, 0x0D1420);
    gfx_hline(0, H - 48, W, LINE);
    gfx_text(32, H - 31, "RudyOS 0.3.0  |  from-scratch x86_64 kernel  |  framebuffer GUI + kernel HTTP server", MUTED, 0x0D1420);
    gfx_text(W - 260, H - 31, "dashboard: http://<ip>/", TEXT, 0x0D1420);
}

static void draw_dynamic(void)
{
    int W = (int)g_gfx.w, H = (int)g_gfx.h;
    int lx = 32, lw = (W - 96) * 55 / 100;
    int rx = lx + lw + 32, rw = W - rx - 32;

    /* clock in header */
    gfx_fill(W - 720, 22, 270, 32, 0x0D1420);
    char up[32];
    fmt_uptime(up, sizeof(up));
    gfx_text(W - 712, 30, "uptime", MUTED, 0x0D1420);
    gfx_text(W - 712 + 64, 30, up, TEXT, 0x0D1420);

    /* uptime value in system card */
    panel(lx, 96, lw, 210, "SYSTEM");
    text2(lx + 16, 140, up, TEXT, PANEL);
    gfx_text(lx + 16, 180, "uptime", MUTED, PANEL);
    kv_row(lx + 16, 210, lw - 32, "architecture", "x86_64 long mode", TEXT);
    kv_row(lx + 16, 228, lw - 32, "display", "1920x1080 @ 32bpp", TEXT);
    kv_row(lx + 16, 246, lw - 32, "timer", "PIT 100 Hz", TEXT);
    kv_row(lx + 16, 264, lw - 32, "interrupts", "IDT + PIC, SSE2 enabled", TEXT);

    /* network numbers */
    char n[32];
    int cw = (lw - 24) / 2;
    ksnprintf(n, sizeof(n), "%u", (unsigned)net_rx_packets());
    gfx_fill(lx + cw + 40 + (cw - 32) - 64, 396, 64, 16, PANEL);
    gfx_text(lx + cw + 40 + (cw - 32) - (int)strlen(n) * 8, 396, n, TEXT, PANEL);
    ksnprintf(n, sizeof(n), "%u", (unsigned)net_tx_packets());
    gfx_fill(lx + cw + 40 + (cw - 32) - 64, 414, 64, 16, PANEL);
    gfx_text(lx + cw + 40 + (cw - 32) - (int)strlen(n) * 8, 414, n, TEXT, PANEL);
    ksnprintf(n, sizeof(n), "%u", (unsigned)net_http_requests());
    gfx_fill(lx + cw + 40 + (cw - 32) - 64, 432, 64, 16, PANEL);
    gfx_text(lx + cw + 40 + (cw - 32) - (int)strlen(n) * 8, 432, n, TEXT, PANEL);

    /* console lines */
    int lines = (H - 96 - 64 - 210) / 16;
    if (lines > LOG_LINES) lines = LOG_LINES;
    int i, start = log_count - lines;
    if (start < 0) start = 0;
    int y = 166;
    for (i = start; i < log_count; i++) {
        int idx = (log_head - log_count + i + LOGRING) % LOGRING;
        gfx_fill(rx + 16, y, rw - 32, 16, PANEL);
        gfx_text(rx + 16, y, logring[idx], 0xC9D4E3, PANEL);
        y += 18;
    }

    /* input line */
    int iy = H - 64 - 40;
    gfx_fill(rx + 1, iy, rw - 2, 30, 0x0B1018);
    gfx_rect(rx + 1, iy, rw - 2, 30, LINE);
    gfx_text(rx + 14, iy + 7, "rudyos>", ACCENT, 0x0B1018);
    char cur[210];
    strncpy(cur, input, sizeof(cur) - 4);
    cur[sizeof(cur) - 4] = 0;
    gfx_text(rx + 14 + 72, iy + 7, cur, TEXT, 0x0B1018);
    gfx_fill(rx + 14 + 72 + input_len * 8, iy + 7, 8, 14, 0x39465A);
}

/* ------------------------------ public ------------------------------ */

void gui_init(void)
{
    int mx, my;
    u8 btn;
    extern void mouse_get(int *x, int *y, u8 *buttons);
    mouse_get(&mx, &my, &btn);
    active = 1;
    inited = 1;
    draw_desktop();
    last_mx = mx;
    last_my = my;
    draw_cursor(mx, my);
}

void gui_tick(void)
{
    if (!active || !inited) return;
    u32 now = (u32)timer_ms();
    if ((u32)(now - last_draw_ms) >= 250) {
        last_draw_ms = now;
        draw_dynamic();

        int mx, my;
        u8 btn;
        extern void mouse_get(int *x, int *y, u8 *buttons);
        mouse_get(&mx, &my, &btn);
        (void)btn;
        if (mx != last_mx || my != last_my) {
            /* repaint the old cursor area with the dynamic content beneath it */
            draw_dynamic();
            draw_cursor(mx, my);
            last_mx = mx;
            last_my = my;
        }
    }
}

int gui_handle_key(char c)
{
    if (!active) return 0;
    if (c == '\n') {
        input[input_len] = 0;
        draw_dynamic();
        char echo[240];
        ksnprintf(echo, sizeof(echo), "rudyos> %s", input);
        gui_log_line(echo);
        input_len = 0;
        input[0] = 0;
        __asm__ volatile("cli");
        shell_exec(echo + 8);
        __asm__ volatile("sti");
        draw_dynamic();
        return 1;
    }
    if (c == '\b') {
        if (input_len > 0) {
            input_len--;
            input[input_len] = 0;
            draw_dynamic();
        }
        return 1;
    }
    if (c >= 32 && c < 127 && input_len < (int)sizeof(input) - 1) {
        input[input_len++] = c;
        input[input_len] = 0;
        draw_dynamic();
        return 1;
    }
    return 1;
}
