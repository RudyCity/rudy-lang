/* RudyOS desktop ABI shared by the kernel and the ring-3 compositor.
 *
 * These numbers live outside the Linux syscall range on purpose: the Linux
 * numbers stay exactly as busybox/Alpine expect them, and this private block is
 * only understood by os/user/desktop.c.
 *
 * Why C: this header is included by freestanding kernel code and by a
 * no-libc userland ELF.  There is no `.rdy` interpreter that can run on RudyOS
 * yet (docs/RUDY-ON-RUDYOS.md §1: "Not today"), so the descriptor layout has to
 * be expressed in a header both sides already compile.
 */
#ifndef RUDYOS_UAPI_H
#define RUDYOS_UAPI_H

/* Syscall numbers (rax). */
#define RDY_SYS_FBINFO   0x500   /* (RdyFbInfo *out, void *fontbuf)           */
#define RDY_SYS_INPUT    0x501   /* (RdyInput *out)                           */
#define RDY_SYS_LOG      0x502   /* (char *buf, unsigned long len)            */
#define RDY_SYS_SHCMD    0x503   /* (const char *cmd)                         */
#define RDY_SYS_STATS    0x504   /* (RdyStats *out)                           */
#define RDY_SYS_UPTIME   0x505   /* () -> milliseconds                        */

/* Where the framebuffer is mapped into the compositor's address space. */
#define RDY_FB_VA        0x20000000UL

/* The VGA BIOS font is 256 glyphs x 16 bytes, copied into a user buffer. */
#define RDY_FONT_BYTES   4096UL

typedef struct {
    unsigned long fb;      /* user VA of pixel (0, 0) */
    unsigned long w;
    unsigned long h;
    unsigned long pitch;   /* bytes per scan line */
} RdyFbInfo;

typedef struct {
    int ch;                /* -1 when no key is pending */
    int mx, my;            /* absolute PS/2 cursor */
    unsigned buttons;      /* bit 0 = left, bit 2 = right */
} RdyInput;

typedef struct {
    unsigned long uptime_ms;
    unsigned long mem_usable;
    unsigned long mem_total;
    unsigned long rx;
    unsigned long tx;
    unsigned long http;
    unsigned long apps;    /* files in the ramfs */
    unsigned long net_ready;
    char ip[16];
} RdyStats;

#endif /* RUDYOS_UAPI_H */
