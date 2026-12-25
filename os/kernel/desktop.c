/* Kernel half of the userland desktop: the syscalls a ring-3 compositor needs.
 *
 * This file is C because it is kernel code (freestanding, no libc, ring 0), the
 * same documented exemption as the rest of os/kernel.  The compositor it serves
 * is a normal ring-3 ELF (os/user/desktop.c).
 *
 * Design notes:
 *  - The framebuffer is MMIO at 0xfd000000, far above the 1 GiB limit of
 *    paging_map_2m(), so the kernel installs it at RDY_FB_VA (0x20000000) in the
 *    caller's own page space, one 2 MiB page at a time.  That window is unused
 *    by the image (4..128 MiB), the brk heap (right after the image) and the
 *    stack (0x30000000), so nothing is shadowed.
 *  - User pointers are validated with the same rule syscall.c uses: inside
 *    [USER_BASE, 1 GiB).  The check is duplicated here instead of exported from
 *    syscall.c because the two files must stay independently testable.
 *  - Commands that would re-enter user mode from inside a syscall (`run ...`)
 *    and the intentional panic demo (`crash`) are refused: nesting a second
 *    iretq into ring 3 while the compositor is inside a syscall gate is not a
 *    supported transition yet.
 */
#include "rudyos.h"
#include "paging.h"
#include "ramfs.h"
#include "rudyos_uapi.h"

#define ERR(e) ((u64)(i64)(-(i64)(e)))
#define EFAULT_ 14
#define ENOMEM_ 12
#define EPERM_  1
#define EINVAL_ 22

#define USER_SAFE_LIMIT 0x40000000ULL

static int ptr_ok(u64 addr, u64 len)
{
    if (addr < USER_BASE) return 0;
    if (addr + len < addr) return 0;
    if (addr + len > USER_SAFE_LIMIT) return 0;
    return 1;
}

static int copy_out(u64 dst, const void *src, u64 len)
{
    if (ptr_ok(dst, len) == 0) return -1;
    memcpy((void *)(usize)dst, src, (usize)len);
    return 0;
}

u64 rdy_sys_fbinfo(u64 out_u, u64 font_u)
{
    RdyFbInfo info;
    u64 cr3, phys, off, base, bytes, pages, i;

    if (ptr_ok(out_u, sizeof(info)) == 0) return ERR(EFAULT_);
    if (font_u != 0 && ptr_ok(font_u, RDY_FONT_BYTES) == 0) return ERR(EFAULT_);

    cr3  = paging_space_current();
    phys = (u64)(usize)g_gfx.fb;
    off  = phys & (PAGING_2M - 1);
    base = phys - off;
    bytes = (u64)g_gfx.pitch * (u64)g_gfx.h + off;
    pages = (bytes + PAGING_2M - 1) / PAGING_2M;
    if (pages == 0 || pages > 8) return ERR(ENOMEM_);

    for (i = 0; i < pages; i++) {
        if (paging_map_2m(cr3, (u64)RDY_FB_VA + i * PAGING_2M,
                          base + i * PAGING_2M, 1) != 0)
            return ERR(ENOMEM_);
    }

    info.fb    = (u64)RDY_FB_VA + off;
    info.w     = g_gfx.w;
    info.h     = g_gfx.h;
    info.pitch = g_gfx.pitch;

    if (font_u != 0 && g_gfx.font_addr != 0)
        memcpy((void *)(usize)font_u, (const void *)(usize)g_gfx.font_addr,
               (usize)RDY_FONT_BYTES);

    if (copy_out(out_u, &info, sizeof(info)) != 0) return ERR(EFAULT_);
    return 0;
}

u64 rdy_sys_input(u64 ev_u)
{
    RdyInput ev;
    u8 buttons;
    if (ptr_ok(ev_u, sizeof(ev)) == 0) return ERR(EFAULT_);
    ev.ch = kbd_getchar();
    mouse_get(&ev.mx, &ev.my, &buttons);
    ev.buttons = buttons;
    if (copy_out(ev_u, &ev, sizeof(ev)) != 0) return ERR(EFAULT_);
    return 0;
}

u64 rdy_sys_log(u64 buf_u, u64 len)
{
    char line[200];
    int n;
    if (len == 0) return 0;
    if (len > sizeof(line) - 1) len = sizeof(line) - 1;
    if (ptr_ok(buf_u, len) == 0) return ERR(EFAULT_);
    n = gui_log_read(line, (int)len);
    if (n <= 0) return 0;
    if (copy_out(buf_u, line, (u64)n) != 0) return ERR(EFAULT_);
    return (u64)n;
}

u64 rdy_sys_shcmd(u64 cmd_u, u64 len)
{
    char cmd[200];
    u64 i;
    if (len == 0 || len >= sizeof(cmd)) return ERR(EINVAL_);
    if (ptr_ok(cmd_u, len) == 0) return ERR(EFAULT_);
    for (i = 0; i < len; i++)
        cmd[i] = *(const char *)(usize)(cmd_u + i);
    cmd[len] = 0;

    /* Refused on purpose -- see the file comment. */
    if (strncmp(cmd, "run ", 4) == 0 || strcmp(cmd, "run") == 0) return ERR(EPERM_);
    if (strcmp(cmd, "crash") == 0) return ERR(EPERM_);

    shell_exec(cmd);
    return 0;
}

u64 rdy_sys_stats(u64 st_u)
{
    RdyStats st;
    if (ptr_ok(st_u, sizeof(st)) == 0) return ERR(EFAULT_);
    st.uptime_ms = timer_ms();
    st.mem_usable = mem_usable_bytes();
    st.mem_total  = mem_total_bytes();
    st.rx = net_rx_packets();
    st.tx = net_tx_packets();
    st.http = net_http_requests();
    st.apps = (u64)ramfs_count();
    st.net_ready = net_ready() ? 1 : 0;
    memset(st.ip, 0, sizeof(st.ip));
    if (st.net_ready) strncpy(st.ip, net_ip_str(), sizeof(st.ip) - 1);
    if (copy_out(st_u, &st, sizeof(st)) != 0) return ERR(EFAULT_);
    return 0;
}

u64 rdy_sys_uptime(void)
{
    return timer_ms();
}

/* Launch the compositor.  Returns 0 when it was started at least once; after a
 * ring-3 fault the call returns and the kernel keeps running, so callers can
 * decide whether to relaunch it or fall back to the text shell. */
int desktop_launch(void)
{
    int attempt;
    for (attempt = 0; attempt < 2; attempt++) {
        int code = elf_exec("/apps/desktop");
        kprintf("desktop     : compositor exited (code %d, attempt %d)\n",
                code, attempt + 1);
        if (code == -1) return 0;      /* image missing: nothing to retry */
    }
    return 1;
}
