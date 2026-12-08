/* Interactive kernel shell. */
#include "rudyos.h"
#include "ramfs.h"

static char line[256];
static int line_len = 0;
static int suppress_prompt = 0;

static void prompt(void)
{
    kprintf("rudyos> ");
}

static void print_help(void)
{
    kprintf("commands:\n");
    kprintf("  help      show this help\n");
    kprintf("  sysinfo   hardware and boot summary\n");
    kprintf("  mem       memory map summary\n");
    kprintf("  net       network stack status\n");
    kprintf("  apps      list files in the ramfs\n");
    kprintf("  run PATH  run a static ELF64 in ring 3 (e.g. run /apps/hello)\n");
    kprintf("  uptime    time since boot\n");
    kprintf("  clear     clear the console\n");
    kprintf("  echo ARG  print ARG\n");
    kprintf("  crash     trigger a CPU exception (panic demo)\n");
    kprintf("  reboot    reboot the machine\n");
    kprintf("  halt      power off the machine\n");
}

static void cmd_sysinfo(void)
{
    kprintf("kernel   : RudyOS 0.5.40, x86_64 long mode, ring 0\n");
    kprintf("framebuf : %ux%u %ubpp\n", (unsigned)g_gfx.w, (unsigned)g_gfx.h, 32u);
    kprintf("memory   : %u MB usable of %u MB\n",
            (unsigned)(mem_usable_bytes() / (1024 * 1024)),
            (unsigned)(mem_total_bytes() / (1024 * 1024)));
    kprintf("timer    : 100 Hz, %u ticks (%u s)\n",
            (unsigned)timer_ticks(), (unsigned)(timer_ms() / 1000));
    kprintf("network  : %s\n", net_ready() ? net_ip_str() : "not ready");
    kprintf("packets  : rx=%u tx=%u http=%u\n",
            (unsigned)net_rx_packets(), (unsigned)net_tx_packets(),
            (unsigned)net_http_requests());
}

void shell_exec(const char *cmdline)
{
    char buf[256];
    const char *arg;
    strncpy(buf, cmdline, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = 0;

    arg = buf;
    while (*arg == ' ') arg++;

    if (!*arg) return;
    if (!strcmp(arg, "help")) { print_help(); return; }
    if (!strcmp(arg, "sysinfo")) { cmd_sysinfo(); return; }
    if (!strcmp(arg, "mem")) {
        kprintf("usable %u MB, address space 4 GiB identity mapped\n",
                (unsigned)(mem_usable_bytes() / (1024 * 1024)));
        return;
    }
    if (!strcmp(arg, "net")) {
        if (net_ready())
            kprintf("eth0 up, %s/24, http://%s:%u\n", net_ip_str(), net_ip_str(), 80u);
        else
            kprintf("no network device ready\n");
        return;
    }
    if (!strcmp(arg, "uptime")) {
        u64 s = timer_ms() / 1000;
        kprintf("up %u days %u:%02u:%02u\n", (unsigned)(s / 86400),
                (unsigned)((s % 86400) / 3600), (unsigned)((s % 3600) / 60),
                (unsigned)(s % 60));
        return;
    }
    if (!strcmp(arg, "clear")) { console_clear(); return; }
    if (!strcmp(arg, "apps")) {
        int i;
        kprintf("ramfs: %d file(s)\n", ramfs_count());
        for (i = 0; i < ramfs_count(); i++)
            kprintf("  %-20s %u bytes\n", ramfs_name(i), (unsigned)ramfs_len(i));
        return;
    }
    if (!strncmp(arg, "run ", 4)) {
        char buf[256];
        char pathbuf[64];
        const char *argv[16];
        const char *base;
        int argc = 0;
        char *p2;

        strncpy(buf, arg + 4, sizeof(buf) - 1);
        buf[sizeof(buf) - 1] = 0;
        p2 = buf;
        while (*p2 && argc < 15) {
            while (*p2 == ' ') p2++;
            if (!*p2) break;
            argv[argc++] = p2;
            while (*p2 && *p2 != ' ') p2++;
            if (*p2) *p2++ = 0;
        }
        if (argc == 0) { kprintf("usage: run PATH [args...]\n"); return; }
        strncpy(pathbuf, argv[0], sizeof(pathbuf) - 1);
        pathbuf[sizeof(pathbuf) - 1] = 0;
        base = pathbuf;
        for (p2 = pathbuf; *p2; p2++) if (*p2 == '/') base = p2 + 1;
        argv[0] = base;
        kprintf("exec: %s (argc=%d)\n", pathbuf, argc);
        int code = elf_exec_argv(pathbuf, argv, argc);
        if (code < 0) kprintf("exec failed: %d\n", code);
        else kprintf("exit code: %d\n", code);
        return;
    }
    if (!strcmp(arg, "reboot")) { kprintf("rebooting...\n"); timer_sleep_ms(100); reboot(); return; }
    if (!strcmp(arg, "halt")) { kprintf("powering off...\n"); timer_sleep_ms(100); shutdown(); return; }
    if (!strcmp(arg, "crash")) { __asm__ volatile("ud2"); return; }
    if (!strncmp(arg, "echo ", 5)) { kprintf("%s\n", arg + 5); return; }

    kprintf("unknown command: %s (try 'help')\n", arg);
}

void shell_run(void)
{
    kprintf("xterm-style console ready\n");
    prompt();
    for (;;) {
        int c = kbd_getchar();
        if (c < 0) {
            net_poll();
            gui_tick();
            __asm__ volatile("hlt");
            continue;
        }
        if (gui_active()) {
            gui_handle_key((char)c);
            continue;
        }
        if (gui_active() && gui_handle_key((char)c)) continue;

        if (c == '\n') {
            line[line_len] = 0;
            kprintf("\n");
            shell_exec(line);
            line_len = 0;
            if (!suppress_prompt) prompt();
            suppress_prompt = 0;
        } else if (c == '\b') {
            if (line_len > 0) {
                line_len--;
                kprintf("\b");
            }
        } else if (c == 0x0C) {
            console_clear();
            prompt();
            if (line_len) kprintf("%s", line);
        } else if (c >= 32 && c < 127 && line_len < (int)sizeof(line) - 1) {
            line[line_len++] = (char)c;
            console_putc((char)c);
            serial_putc((char)c);
        }
    }
}
