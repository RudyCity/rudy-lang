/* Weak fallbacks for subsystems implemented by other translations units.
 * Strong definitions in ramfs.c / elf.c / user.S override these at link time,
 * which lets the kernel build and boot while those modules are still landing.
 */
#include "rudyos.h"
#include "ramfs.h"

__attribute__((weak)) void net_init(void) {}
__attribute__((weak)) void net_poll(void) {}
__attribute__((weak)) int net_ready(void) { return 0; }
__attribute__((weak)) const char *net_ip_str(void) { return "0.0.0.0"; }
__attribute__((weak)) u64 net_rx_packets(void) { return 0; }
__attribute__((weak)) u64 net_tx_packets(void) { return 0; }
__attribute__((weak)) u64 net_http_requests(void) { return 0; }

__attribute__((weak)) void gui_init(void) {}
__attribute__((weak)) void gui_tick(void) {}
__attribute__((weak)) int gui_handle_key(char c) { (void)c; return 0; }
__attribute__((weak)) int gui_active(void) { return 0; }

/* ---- ramfs fallbacks (ramfs.c provides the real implementation) ---- */
__attribute__((weak)) int ramfs_init(void) { return 0; }
__attribute__((weak)) int ramfs_add(const char *p, const void *d, u32 l)
{ (void)p; (void)d; (void)l; return -1; }
__attribute__((weak)) int ramfs_lookup(const char *p, const u8 **d, u32 *l)
{ (void)p; (void)d; (void)l; return -1; }
__attribute__((weak)) int ramfs_open(const char *p, int f) { (void)p; (void)f; return -1; }
__attribute__((weak)) int ramfs_read(int fd, void *b, u32 n) { (void)fd; (void)b; (void)n; return -1; }
__attribute__((weak)) int ramfs_write(int fd, const void *b, u32 n) { (void)fd; (void)b; (void)n; return -1; }
__attribute__((weak)) int ramfs_close(int fd) { (void)fd; return -1; }
__attribute__((weak)) int ramfs_size(int fd) { (void)fd; return -1; }
__attribute__((weak)) int ramfs_count(void) { return 0; }
__attribute__((weak)) const char *ramfs_name(int i) { (void)i; return ""; }
__attribute__((weak)) const u8 *ramfs_data(int i) { (void)i; return 0; }
__attribute__((weak)) u32 ramfs_len(int i) { (void)i; return 0; }

/* ---- user mode fallbacks (elf.c / user.S provide the real ones) ---- */
__attribute__((weak)) u64 g_user_kernel_rsp;
__attribute__((weak)) u64 g_user_kernel_rip;
__attribute__((weak)) volatile u64 g_user_exit_code;

__attribute__((weak)) int elf_exec(const char *path)
{ (void)path; return -38; }

__attribute__((weak)) int elf_exec_argv(const char *path, const char *const argv[], int argc)
{ (void)path; (void)argv; (void)argc; return -38; }

__attribute__((weak)) int ramfs_add_external(const char *p, const void *d, u32 l)
{ (void)p; (void)d; (void)l; return -1; }

__attribute__((weak)) void user_return(u64 rsp, u64 rip, u64 code)
{
    (void)rsp; (void)rip; (void)code;
    for (;;) __asm__ volatile("cli; hlt");
}
