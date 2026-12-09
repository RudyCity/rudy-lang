/* RudyOS kernel public header. */
#ifndef RUDYOS_H
#define RUDYOS_H

typedef unsigned char      u8;
typedef signed char        i8;
typedef unsigned short     u16;
typedef signed short       i16;
typedef unsigned int       u32;
typedef signed int         i32;
typedef unsigned long long u64;
typedef signed long long   i64;
typedef unsigned long      usize;

#define NULL ((void *)0)

/* ---- boot info passed from stage 2 (physical 0x7800) ---- */
typedef struct {
    u32 magic;          /* 'RUDO' = 0x5255444F */
    u32 fb_addr;
    u32 fb_pitch;
    u32 fb_width;
    u32 fb_height;
    u32 fb_bpp;
    u32 font_addr;      /* BIOS 8x16 font, 256 * 16 bytes */
    u32 font_rows;
    u32 e820_addr;
    u32 e820_count;
    u32 boot_drive;
    u32 kernel_sectors;
} BootInfo;

typedef struct {
    u64 base;
    u64 length;
    u32 type;
    u32 acpi;
} __attribute__((packed)) E820Entry;

#define E820_USABLE 1

/* ---- string.c ---- */
void *memset(void *dst, int c, usize n);
void *memcpy(void *dst, const void *src, usize n);
void *memmove(void *dst, const void *src, usize n);
int   memcmp(const void *a, const void *b, usize n);
usize strlen(const char *s);
int   strcmp(const char *a, const char *b);
int   strncmp(const char *a, const char *b, usize n);
char *strcpy(char *d, const char *s);
char *strncpy(char *d, const char *s, usize n);
int   kvsnprintf(char *buf, usize size, const char *fmt, __builtin_va_list ap);
int   ksnprintf(char *buf, usize size, const char *fmt, ...);
u64   parse_u64(const char *s);

/* ---- port I/O ---- */
void outb(u16 port, u8 val);
void outw(u16 port, u16 val);
void outl(u16 port, u32 val);
u8   inb(u16 port);
u16  inw(u16 port);
u32  inl(u16 port);
void io_wait(void);

/* ---- PIC ---- */
void pic_init(void);
void pic_eoi(int irq);
void pic_mask_all(void);

/* ---- serial.c ---- */
void serial_init(void);
void serial_putc(char c);
void serial_puts(const char *s);

/* ---- console.c ---- */
void console_init(void);
void console_putc(char c);
void console_puts(const char *s);
void console_clear(void);
void console_set_color(u32 fg, u32 bg);
int  console_cols(void);
int  console_rows(void);
void kprintf(const char *fmt, ...);

/* ---- graphics ---- */
typedef struct {
    volatile u32 *fb;
    u32 w, h, pitch;
    u32 font_addr;
    u32 font_rows;
} Gfx;

extern Gfx g_gfx;

void gfx_init(BootInfo *bi);
void gfx_pixel(int x, int y, u32 rgb);
void gfx_fill(int x, int y, int w, int h, u32 rgb);
void gfx_rect(int x, int y, int w, int h, u32 rgb);
void gfx_hline(int x, int y, int w, u32 rgb);
void gfx_vline(int x, int y, int h, u32 rgb);
void gfx_gradient(int x, int y, int w, int h, u32 top, u32 bottom);
void gfx_char(int x, int y, unsigned char ch, u32 fg, u32 bg);
void gfx_text(int x, int y, const char *s, u32 fg, u32 bg);
u32  gfx_blend(u32 a, u32 b, int t);
u32  rgb(u8 r, u8 g, u8 b);

/* ---- idt / irq ---- */
void gdt_init(void);
void idt_init(void);
void pic_init(void);
void irq_mask(u8 irq);
void irq_unmask(u8 irq);
void interrupts_enable(void);
void interrupts_disable(void);

typedef struct {
    u64 rax, rbx, rcx, rdx, rsi, rdi, rbp, r8, r9, r10, r11, r12, r13, r14, r15;
    u64 vec, err;
    u64 rip, cs, rflags, rsp, ss;
} Regs;

/* ---- timer ---- */
void timer_init(u32 hz);
u64  timer_ticks(void);
u64  timer_ms(void);
void timer_sleep_ms(u64 ms);

/* ---- keyboard ---- */
void kbd_init(void);
int  kbd_getchar(void);      /* -1 when empty */
void kbd_push(char c);

/* ---- mouse ---- */
int  mouse_init(void);
void mouse_irq(void);
void mouse_get(int *x, int *y, u8 *buttons);
int  mouse_ready(void);

/* ---- shell ---- */
void shell_run(void);
void shell_exec(const char *line);

/* ---- misc ---- */
void  hlt_loop(void);
void  reboot(void);
void  shutdown(void);
u64   mem_total_bytes(void);
u64   mem_usable_bytes(void);
u64   shm_phys_for(u64 va, int owner_pid);  /* shared mmap frame (fork) */
void  futex_selftest(void);
void  enter_user_regs(u64 entry, u64 rsp, u64 rax_value, const u64 *regs);
void  syscall_fork_regs(u64 out[6]);
void  panic(const char *msg);

/* ---- PCI / net (net.c) ---- */
void net_init(void);
void net_poll(void);
int  net_ready(void);
const char *net_ip_str(void);
u64  net_rx_packets(void);
u64  net_tx_packets(void);
u64  net_http_requests(void);

/* ---- PCI ---- */u32  pci_read32(u8 bus, u8 dev, u8 func, u8 off);
void pci_write32(u8 bus, u8 dev, u8 func, u8 off, u32 val);
u32  pci_find(u16 vendor, u16 device);
void pci_enable(u32 loc);

/* ---- gui ---- */
void gui_init(void);
void gui_tick(void);
int  gui_handle_key(char c);
int  gui_active(void);
void gui_log_line(const char *line);
void net_mac_str(char *out);

/* ---- ATA / app image (v0.3) ---- */
u32  ata_load_app_image(void);
const void *ata_app_image(void);
u32  ata_app_image_len(void);
int  ata_read_sectors(u32 lba, u32 count, void *dst);
int  ata_read_multi(u32 lba, u32 count, void *dst);
int  ata_write_sectors(u32 lba, u32 count, const void *src);
u32  ata_load_second_app(void);
const void *ata_second_app(void);
u32  ata_second_app_len(void);
void disk_scratch_demo(void);      /* v0.4: read/write the reserved scratch sector */
int  ramfs_add_external(const char *path, const void *data, u32 len);

/* ---- user mode / syscalls / ELF (v0.2) ---- */
#define USER_BASE       0x00400000ULL     /* first user code page */
#define USER_IMAGE_LIMIT 0x08000000ULL    /* ELF segments must end below this */
#define USER_LIMIT      0x80000000ULL     /* any user address (image + stack) */
#define USER_STACK_TOP  0x30100000ULL     /* inside the 0x30000000 page: 1 MiB of downward stack room */
#define USER_STACK_SIZE 0x00040000ULL

#define SYS_READ    0
#define SYS_WRITE   1
#define SYS_OPEN    2
#define SYS_CLOSE   3
#define SYS_MMAP    9
#define SYS_BRK     12
#define SYS_GETPID  39
#define SYS_EXIT    60

void tss_init(void);                 /* builds the TSS and loads it */
void tss_set_kernel_stack(u64 rsp0); /* per-task kernel stack for ring3 entry */
u64  tss_default_stack(void);        /* shared kernel/syscall stack top */
void enter_user(u64 entry, u64 user_rsp) __attribute__((noreturn));
void enter_user3(u64 entry, u64 user_rsp, u64 rax_value) __attribute__((noreturn));
void syscall_init(void);             /* installs the DPL-3 int 0x80 gate */
void syscall_dispatch(Regs *r);      /* int 0x80 handler, returns in rax */
void syscall_user_begin(void);       /* reset per-process heap/mmap/watchdog */
void syscall_state_save(u64 *brk, u64 *mmap_next, u64 *first_ms);
void syscall_state_load(u64 brk, u64 mmap_next, u64 first_ms);
void syscall_close_all_fds(void);  /* release a dying process's descriptors */
void idt_set_gate(int vec, void *fn, u8 dpl);
int  user_map(u64 addr, u64 size, int user); /* set/clear U/S on 2 MiB pages */
int  elf_exec(const char *path);     /* run a static ELF64, return exit code */
int  elf_exec_argv(const char *path, const char *const argv[], int argc);
void user_return(u64 kernel_rsp, u64 kernel_rip, u64 code)
    __attribute__((noreturn));
void usermode_banner(void);

#endif
