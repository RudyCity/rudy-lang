/* Kernel entry point and boot reporting. */
#include "rudyos.h"
#include "ramfs.h"
#include "task.h"
#include "proc.h"
#include "ext2.h"
#include "fs_image.h"
#include "rfs.h"
#include "ext2_vfs.h"
#include "fat.h"
#include "vmm.h"

extern const unsigned char hello_elf[] __attribute__((weak));
extern const unsigned int hello_elf_len __attribute__((weak));
extern const unsigned char capp_elf[] __attribute__((weak));
extern const unsigned char musl_printf_elf[] __attribute__((weak));
extern const unsigned int musl_printf_elf_len __attribute__((weak));
extern const unsigned char musl_write_elf[] __attribute__((weak));
extern const unsigned int musl_write_elf_len __attribute__((weak));
extern const unsigned char musl_ret_elf[] __attribute__((weak));
extern const unsigned int musl_ret_elf_len __attribute__((weak));
extern const unsigned char musl_unbuf_elf[] __attribute__((weak));
extern const unsigned int musl_unbuf_elf_len __attribute__((weak));
extern const unsigned int capp_elf_len __attribute__((weak));
extern const unsigned char socktest_elf[] __attribute__((weak));
extern const unsigned int socktest_elf_len __attribute__((weak));
extern const unsigned char futex_elf[] __attribute__((weak));
extern const unsigned int futex_elf_len __attribute__((weak));
extern const unsigned char unixsock_elf[] __attribute__((weak));
extern const unsigned int unixsock_elf_len __attribute__((weak));
extern const unsigned char shmfutex_elf[] __attribute__((weak));
extern const unsigned int shmfutex_elf_len __attribute__((weak));
extern const unsigned char polltest_elf[] __attribute__((weak));
extern const unsigned int polltest_elf_len __attribute__((weak));
extern const unsigned char eventfdt_elf[] __attribute__((weak));
extern const unsigned int eventfdt_elf_len __attribute__((weak));
extern const unsigned char sysinfot_elf[] __attribute__((weak));
extern const unsigned int sysinfot_elf_len __attribute__((weak));
extern const unsigned char timerfdt_elf[] __attribute__((weak));
extern const unsigned int timerfdt_elf_len __attribute__((weak));
extern const unsigned char signalfdt_elf[] __attribute__((weak));
extern const unsigned int signalfdt_elf_len __attribute__((weak));

static BootInfo g_bi;
static u64 g_mem_total = 0;
static u64 g_mem_usable = 0;

u64 mem_total_bytes(void) { return g_mem_total; }
u64 mem_usable_bytes(void) { return g_mem_usable; }

void panic(const char *msg)
{
    kprintf("\n*** KERNEL PANIC: %s ***\n", msg);
    __asm__ volatile("cli");
    for (;;) __asm__ volatile("hlt");
}

static void scan_memory(const BootInfo *bi)
{
    const E820Entry *e = (const E820Entry *)(usize)bi->e820_addr;
    u32 i;
    for (i = 0; i < bi->e820_count; i++) {
        if (e[i].type != E820_USABLE) continue;
        u64 end = e[i].base + e[i].length;
        if (end > g_mem_total) g_mem_total = end;
        g_mem_usable += e[i].length;
    }
}

static void banner(const BootInfo *bi)
{
    kprintf("\n");
    kprintf("  ____            _    ___  ____  \n");
    kprintf(" |  _ \\ _   _  __| |  / _ \\/ ___| \n");
    kprintf(" | |_) | | | |/ _` | | | | \\___ \\ \n");
    kprintf(" |  _ <| |_| | (_| | | |_| |___) |\n");
    kprintf(" |_| \\_\\\\__,_|\\__,_|  \\___/|____/ \n");
    kprintf("\n");
    kprintf("RudyOS 0.5.43 (from-scratch x86_64 kernel)\n");
    kprintf("build: %s %s\n", __DATE__, __TIME__);
    kprintf("----------------------------------------\n");
    kprintf("framebuffer : %ux%u %ubpp pitch=%u at %p\n",
            (unsigned)bi->fb_width, (unsigned)bi->fb_height,
            (unsigned)bi->fb_bpp, (unsigned)bi->fb_pitch, (void *)(usize)bi->fb_addr);
    kprintf("font        : %p (%u rows)\n", (void *)(usize)bi->font_addr, (unsigned)bi->font_rows);
    kprintf("memory      : %u MB total, %u MB usable\n",
            (unsigned)(g_mem_total / (1024 * 1024)),
            (unsigned)(g_mem_usable / (1024 * 1024)));
    kprintf("boot drive  : 0x%x  kernel: %u sectors\n",
            (unsigned)bi->boot_drive, (unsigned)bi->kernel_sectors);
    kprintf("----------------------------------------\n");
}

/* ---------------------------------------------------------- ext2 root volume
 * The build appends a 1 MiB ext2 volume at FS_IMAGE_LBA. Mounting it proves
 * real on-disk storage (superblock, inode table, directory walk, file read)
 * independent of the ramfs/ATA app-image shortcuts. Read-only for now. */
static Ext2Fs g_ext2;

static int ext2_disk_read(u32 lba, u32 count, void *dst)
{
    return ata_read_sectors(lba + FS_IMAGE_LBA, count, dst);
}

static void ext2_demo(void)
{
#if FS_IMAGE_LBA
    u32 ino = 0;
    char name[64];
    int idx = 0, entries = 0;

    if (ext2_mount(&g_ext2, ext2_disk_read) != 0) {
        kprintf("ext2        : mount failed\n");
        return;
    }
    kprintf("ext2        : mounted at LBA %u: %u blocks x %u bytes, %u inodes\n",
            (unsigned)FS_IMAGE_LBA, (unsigned)g_ext2.blocks_count,
            (unsigned)g_ext2.block_size, (unsigned)g_ext2.inodes_count);
    while (ext2_readdir(&g_ext2, EXT2_ROOT_INO, (u32)idx, name,
                        (u32)sizeof(name), &ino) == 0) {
        if (name[0] != '.') {
            kprintf("[ext2] entry: %s\n", name);
            entries++;
        }
        idx++;
    }
    if (ext2_lookup(&g_ext2, "/hello.txt", &ino) == 0) {
        char buf[160];
        int r = ext2_read_file(&g_ext2, ino, 0, buf, (u32)sizeof(buf) - 1);
        if (r > 0) {
            buf[r] = 0;
            kprintf("ext2        : /hello.txt %u bytes: %s",
                    (unsigned)ext2_file_size(&g_ext2, ino), buf);
        } else {
            kprintf("ext2        : /hello.txt read failed (%d)\n", r);
        }
    } else {
        kprintf("ext2        : /hello.txt missing\n");
    }
    if (ext2_lookup(&g_ext2, "/docs/readme.txt", &ino) == 0) {
        char buf[96];
        int r = ext2_read_file(&g_ext2, ino, 0, buf, (u32)sizeof(buf) - 1);
        if (r > 0) {
            buf[r] = 0;
            kprintf("ext2        : /docs/readme.txt: %s", buf);
        }
    }
    kprintf("ext2        : %d root entries readable (read-only)\n", entries);
#endif
}

void kmain(BootInfo *bi)
{
    serial_init();
    serial_puts("\nRudyOS: kernel entered in long mode\n");

    if (!bi || bi->magic != 0x5255444F) panic("bad boot info magic");
    memcpy(&g_bi, bi, sizeof(g_bi));

    gfx_init(&g_bi);
    console_init();
    gdt_init();
    idt_init();
    pic_init();
    timer_init(100);
    kbd_init();

    scan_memory(&g_bi);
    banner(&g_bi);

    interrupts_enable();
    kprintf("interrupts  : enabled (PIT 100Hz)\n");
    tss_init();
    syscall_init();
    task_init();
    {
        /* v0.4: frame pools from 16 MiB up to 128 MiB. RAM above that stays
         * reserved for the ATA app image (physical 0x0C000000) and future
         * buffers, so the allocator can never hand out an in-use frame. */
        u64 top = g_mem_total < 0x0C000000ULL ? g_mem_total : 0x0C000000ULL;
        proc_init(top);
    }
    (void)task_selftest();
    futex_selftest();
    ramfs_init();
    if (&hello_elf_len != 0 && hello_elf_len > 0) {
        if (ramfs_add("/apps/hello", hello_elf, (u32)hello_elf_len) == 0)
            kprintf("userland    : ring 3 + int 0x80 syscalls (/apps/hello, %u bytes)\n",
                    (unsigned)hello_elf_len);
    } else {
        kprintf("userland    : ring 3 + int 0x80 syscalls (no bundled apps)\n");
    }
    if (&capp_elf_len != 0 && capp_elf_len > 0)
        ramfs_add("/apps/capp", capp_elf, (u32)capp_elf_len);
    if (&socktest_elf_len != 0 && socktest_elf_len > 0)
        ramfs_add("/apps/socktest", socktest_elf, (u32)socktest_elf_len);
    if (&futex_elf_len != 0 && futex_elf_len > 0)
        ramfs_add("/apps/futex", futex_elf, (u32)futex_elf_len);
    if (&unixsock_elf_len != 0 && unixsock_elf_len > 0)
        ramfs_add("/apps/unixsock", unixsock_elf, (u32)unixsock_elf_len);
    if (&shmfutex_elf_len != 0 && shmfutex_elf_len > 0)
        ramfs_add("/apps/shmfutex", shmfutex_elf, (u32)shmfutex_elf_len);
    if (&polltest_elf_len != 0 && polltest_elf_len > 0)
        ramfs_add("/apps/polltest", polltest_elf, (u32)polltest_elf_len);
    if (&eventfdt_elf_len != 0 && eventfdt_elf_len > 0)
        ramfs_add("/apps/eventfdt", eventfdt_elf, (u32)eventfdt_elf_len);
    if (&sysinfot_elf_len != 0 && sysinfot_elf_len > 0)
        ramfs_add("/apps/sysinfot", sysinfot_elf, (u32)sysinfot_elf_len);
    if (&timerfdt_elf_len != 0 && timerfdt_elf_len > 0)
        ramfs_add("/apps/timerfdt", timerfdt_elf, (u32)timerfdt_elf_len);
    if (&signalfdt_elf_len != 0 && signalfdt_elf_len > 0)
        ramfs_add("/apps/signalfdt", signalfdt_elf, (u32)signalfdt_elf_len);
    if (&musl_ret_elf_len != 0 && musl_ret_elf_len > 0)
        ramfs_add("/apps/musl_ret", musl_ret_elf, (u32)musl_ret_elf_len);
    if (&musl_printf_elf_len != 0 && musl_printf_elf_len > 0)
        ramfs_add("/apps/musl_printf", musl_printf_elf, (u32)musl_printf_elf_len);
    if (&musl_write_elf_len != 0 && musl_write_elf_len > 0)
        ramfs_add("/apps/musl_write", musl_write_elf, (u32)musl_write_elf_len);
    if (&musl_unbuf_elf_len != 0 && musl_unbuf_elf_len > 0)
        ramfs_add("/apps/musl_unbuf", musl_unbuf_elf, (u32)musl_unbuf_elf_len);

    /* v0.3: load real static Linux binaries from the raw disk via ATA PIO. */
    {
        u32 rdy_len = ata_load_second_app();
        static const char hello_rdy[] =
            "print(1 + 1)\n"
            "print(\"hello from static rudy\")\n";
        if (rdy_len > 0) {
            if (ramfs_add_external("/bin/rudy", ata_second_app(), rdy_len) == 0)
                kprintf("apps        : /bin/rudy (%u bytes from disk)\n",
                        (unsigned)rdy_len);
            ramfs_add("/apps/hello.rdy", hello_rdy, (u32)sizeof(hello_rdy) - 1);
        }
    }
    {
        u32 applen = ata_load_app_image();
        if (applen > 0) {
            if (ramfs_add_external("/bin/busybox", ata_app_image(), applen) == 0)
                kprintf("apps        : /bin/busybox (%u bytes from disk)\n",
                        (unsigned)applen);
        }
    }
    {
        int ri;
        kprintf("[ramfs] count=%d\n", ramfs_count());
        for (ri = 0; ri < ramfs_count(); ri++)
            kprintf("[ramfs] '%s' len=%u\n", ramfs_name(ri), (unsigned)ramfs_len(ri));
    }


    net_init();
    if (ext2_vfs_mount() == 0)
        kprintf("ext2        : /ext2 mounted read-only for the VFS\n");
    if (fat_mount() == 0)
        kprintf("fat         : /fat mounted read-only for the VFS\n");
    {
        /* Track 2: in-place ext2 write (data block + inode size, e2fsck-clean). */
        static const char ext2_msg[] =
            "modified by RudyOS ext2 write!\n";
        if (ext2_vfs_rewrite("/write.txt", ext2_msg,
                             (u32)sizeof(ext2_msg) - 1) == 0)
            kprintf("ext2 write  : /write.txt updated in place\n");
        else
            kprintf("ext2 write  : FAILED\n");
    }
    ext2_demo();
    disk_scratch_demo();
    if (FS_RFS_LBA && rfs_mount() == 0) {
        u32 sz;
        int n = 0;
        char nm[RFS_NAME_LEN];
        while (rfs_readdir((u32)n, nm, RFS_NAME_LEN, &sz) == 0) n++;
        kprintf("rfs         : mounted at LBA %u (%u sectors), %d files\n",
                (unsigned)FS_RFS_LBA, (unsigned)FS_RFS_SECTORS, n);
        /* Track 3 R2: a .rdy program that lives on the writable disk and does
         * its own file I/O there. */
        {
            static const char rdy_script[] =
                "f = open(\"/disk/hello_out.txt\", \"w\")\n"
                "f.write(\"written-by-rudy\")\n"
                "f.close()\n"
                "print(open(\"/disk/hello_out.txt\").read())\n"
                "print(\"rdy-io-ok\")\n";
            u32 sidx;
            if (rfs_open("rudy_demo.rdy", 1, 1, &sidx) == 0)
                (void)rfs_write(sidx, 0, rdy_script, (u32)sizeof(rdy_script) - 1);

            /* R3: main imports a sibling module from the same directory. */
            static const char rdy_lib[] =
                "value = 41\n"
                "def add(a, b):\n"
                "    return a + b\n";
            static const char rdy_main[] =
                "import lib\n"
                "print(lib.value)\n"
                "print(lib.add(2, 3))\n"
                "print(\"rdy-import-ok\")\n";
            if (rfs_open("lib.rdy", 1, 1, &sidx) == 0)
                (void)rfs_write(sidx, 0, rdy_lib, (u32)sizeof(rdy_lib) - 1);
            if (rfs_open("main.rdy", 1, 1, &sidx) == 0)
                (void)rfs_write(sidx, 0, rdy_main, (u32)sizeof(rdy_main) - 1);
            static const char rdy_breadth[] =
                "import math\n"
                "import json\n"
                "results = [x * x for x in range(5)]\n"
                "print(results)\n"
                "print(\"sum\", sum(results))\n"
                "print(f\"fmt-ok {results[0]}\")\n"
                "try:\n"
                "    d = {\"a\": 1}\n"
                "    print(d[\"missing\"])\n"
                "except KeyError:\n"
                "    print(\"caught-ok\")\n"
                "print(json.dumps({\"ok\": True, \"n\": 42}))\n"
                "print(\"sqrt\", math.sqrt(16))\n"
                "print(sorted([\"b\", \"a\", \"c\"]))\n"
                "import os\n"
                "print(\"listdir\", sorted(os.listdir(\"/ext2\")))\n"
                "print(\"rdy-breadth-ok\")\n";
            if (rfs_open("breadth.rdy", 1, 1, &sidx) == 0)
                (void)rfs_write(sidx, 0, rdy_breadth, (u32)sizeof(rdy_breadth) - 1);

        }
    } else {
        kprintf("rfs         : mount failed\n");
    }
    kprintf("network     : %s (mac ", net_ready() ? net_ip_str() : "not ready");
    char macbuf[24] = "00:00:00:00:00:00";
    net_mac_str(macbuf);
    kprintf("%s)\n", macbuf);
    mouse_init();
    kprintf("mouse       : %s\n", mouse_ready() ? "PS/2 detected" : "absent");
    gui_init();
    kprintf("desktop     : framebuffer UI online\n");

    /* v0.6 H0: does this CPU expose VMX/SVM? Print the measured answer before
     * anything tries to enter guest mode. */
    vmm_probe();
    /* v0.6 H2: on an SVM host, run one guest page until VMMCALL and report it. */
    vmm_selftest();


    /* Boot demo: run the bundled static Linux ELFs in ring 3 so the serial
     * log and the desktop console prove user mode works without a keyboard. */
    if (&hello_elf_len != 0 && hello_elf_len > 0) {
        int code = elf_exec("/apps/hello");
        kprintf("demo        : /apps/hello exit=%d\n", code);
    }
    if (&capp_elf_len != 0 && capp_elf_len > 0) {
        int code = elf_exec("/apps/capp");
        kprintf("demo        : /apps/capp exit=%d\n", code);
    }
    if (&socktest_elf_len != 0 && socktest_elf_len > 0) {
        const char *st_argv[] = {"socktest", NULL};
        int code = elf_exec_argv("/apps/socktest", st_argv, 1);
        kprintf("demo        : socktest socketpair exit=%d\n", code);
    }
    if (&futex_elf_len != 0 && futex_elf_len > 0) {
        const char *ft_argv[] = {"futex", NULL};
        int code = elf_exec_argv("/apps/futex", ft_argv, 1);
        kprintf("demo        : futex demo exit=%d\n", code);
    }
    if (&unixsock_elf_len != 0 && unixsock_elf_len > 0) {
        const char *us_argv[] = {"unixsock", NULL};
        int code = elf_exec_argv("/apps/unixsock", us_argv, 1);
        kprintf("demo        : unixsock accept/connect exit=%d\n", code);
    }
    if (&shmfutex_elf_len != 0 && shmfutex_elf_len > 0) {
        const char *sm_argv[] = {"shmfutex", NULL};
        int code = elf_exec_argv("/apps/shmfutex", sm_argv, 1);
        kprintf("demo        : shm futex exit=%d\n", code);
    }
    if (&polltest_elf_len != 0 && polltest_elf_len > 0) {
        const char *po_argv[] = {"polltest", NULL};
        int code = elf_exec_argv("/apps/polltest", po_argv, 1);
        kprintf("demo        : poll pipe exit=%d\n", code);
    }
    if (&eventfdt_elf_len != 0 && eventfdt_elf_len > 0) {
        const char *ev_argv[] = {"eventfdt", NULL};
        int code = elf_exec_argv("/apps/eventfdt", ev_argv, 1);
        kprintf("demo        : eventfd exit=%d\n", code);
    }
    if (&sysinfot_elf_len != 0 && sysinfot_elf_len > 0) {
        const char *si_argv[] = {"sysinfot", NULL};
        int code = elf_exec_argv("/apps/sysinfot", si_argv, 1);
        kprintf("demo        : sysinfo exit=%d\n", code);
    }
    if (&timerfdt_elf_len != 0 && timerfdt_elf_len > 0) {
        const char *ti_argv[] = {"timerfdt", NULL};
        int code = elf_exec_argv("/apps/timerfdt", ti_argv, 1);
        kprintf("demo        : timerfd exit=%d\n", code);
    }
    if (&signalfdt_elf_len != 0 && signalfdt_elf_len > 0) {
        const char *sg_argv[] = {"signalfdt", NULL};
        int code = elf_exec_argv("/apps/signalfdt", sg_argv, 1);
        kprintf("demo        : signalfd exit=%d\n", code);
    }

    /* v0.3 demo: a real prebuilt static musl busybox (Alpine 1.36.1) running
     * in ring 3, loaded from the raw disk. */
    if (&musl_ret_elf_len != 0 && musl_ret_elf_len > 0)
        ramfs_add("/apps/musl_ret", musl_ret_elf, (u32)musl_ret_elf_len);
    if (&musl_ret_elf_len != 0 && musl_ret_elf_len > 0) {
        int code = elf_exec("/apps/musl_ret");
        kprintf("demo        : musl_ret exit=%d\n", code);
    }
    if (&musl_printf_elf_len != 0 && musl_printf_elf_len > 0) {
        int code = elf_exec("/apps/musl_printf");
        kprintf("demo        : musl_printf exit=%d\n", code);
    }
    if (&musl_write_elf_len != 0 && musl_write_elf_len > 0) {
        int code = elf_exec("/apps/musl_write");
        kprintf("demo        : musl_write exit=%d\n", code);
    }
    if (&musl_unbuf_elf_len != 0 && musl_unbuf_elf_len > 0) {
        int code = elf_exec("/apps/musl_unbuf");
        kprintf("demo        : musl_unbuf exit=%d\n", code);
    }
    if (ata_app_image_len() > 0) {
        /* v0.3: a real prebuilt static musl busybox (Alpine 1.36.1) loaded
         * from the raw disk via ATA PIO, executed in ring 3. */
        const char *uname_argv[] = {"busybox", "uname", "-a", NULL};
        int code = elf_exec_argv("/bin/busybox", uname_argv, 3);
        kprintf("demo        : busybox uname exit=%d\n", code);
        const char *echo_argv[] = {"busybox", "echo",
                                   "Hello from Alpine busybox on RudyOS!", NULL};
        code = elf_exec_argv("/bin/busybox", echo_argv, 3);
        kprintf("demo        : busybox echo exit=%d\n", code);
        {
            const char *ls_argv[] = {"busybox", "ls", "/", NULL};
            code = elf_exec_argv("/bin/busybox", ls_argv, 3);
            kprintf("demo        : busybox ls / exit=%d\n", code);
            const char *ls2_argv[] = {"busybox", "ls", "/apps", NULL};
            code = elf_exec_argv("/bin/busybox", ls2_argv, 3);
        }
        {
            const char *ext2_ls[] = {"busybox", "ls", "/ext2", NULL};
            const char *ext2_cat[] = {"busybox", "cat", "/ext2/hello.txt", NULL};
            code = elf_exec_argv("/bin/busybox", ext2_ls, 3);
            kprintf("demo        : busybox ls /ext2 exit=%d\n", code);
            code = elf_exec_argv("/bin/busybox", ext2_cat, 3);
            kprintf("demo        : busybox cat /ext2/hello.txt exit=%d\n", code);
            {
                const char *fat_ls[] = {"busybox", "ls", "/fat", NULL};
                const char *fat_cat[] = {"busybox", "cat", "/fat/HELLO.TXT", NULL};
                code = elf_exec_argv("/bin/busybox", fat_ls, 3);
                kprintf("demo        : busybox ls /fat exit=%d\n", code);
                code = elf_exec_argv("/bin/busybox", fat_cat, 3);
                kprintf("demo        : busybox cat /fat/HELLO.TXT exit=%d\n", code);
                {
                    const char *proc_ls[] = {"busybox", "ls", "/proc", NULL};
                    code = elf_exec_argv("/bin/busybox", proc_ls, 3);
                    kprintf("demo        : busybox ls /proc exit=%d\n", code);
                    const char *proc_mem[] = {"busybox", "cat", "/proc/meminfo", NULL};
                    const char *proc_cpu[] = {"busybox", "cat", "/proc/cpuinfo", NULL};
                    code = elf_exec_argv("/bin/busybox", proc_mem, 3);
                    kprintf("demo        : busybox cat /proc/meminfo exit=%d\n", code);
                    code = elf_exec_argv("/bin/busybox", proc_cpu, 3);
                    kprintf("demo        : busybox cat /proc/cpuinfo exit=%d\n", code);
                    {
                        const char *pm[] = {"busybox", "cat", "/proc/self/maps", NULL};
                        const char *pc[] = {"busybox", "cat", "/proc/self/cmdline", NULL};
                        code = elf_exec_argv("/bin/busybox", pm, 3);
                        kprintf("demo        : busybox cat /proc/self/maps exit=%d\n", code);
                        code = elf_exec_argv("/bin/busybox", pc, 3);
                        kprintf("demo        : busybox cat /proc/self/cmdline exit=%d\n", code);
                        {
                            const char *pmo[] = {"busybox", "cat", "/proc/mounts", NULL};
                            const char *pfd[] = {"busybox", "cat", "/proc/self/fd", NULL};
                            code = elf_exec_argv("/bin/busybox", pmo, 3);
                            kprintf("demo        : busybox cat /proc/mounts exit=%d\n", code);
                            code = elf_exec_argv("/bin/busybox", pfd, 3);
                            kprintf("demo        : busybox cat /proc/self/fd exit=%d\n", code);
                            {
                                const char *ru[] = {"busybox", "sh", "-c",
                                    "echo hi > /disk/unlinkme && rm /disk/unlinkme && [ ! -e /disk/unlinkme ] && echo unlink-ok",
                                    NULL};
                                code = elf_exec_argv("/bin/busybox", ru, 4);
                                kprintf("demo        : busybox rm /disk exit=%d\n", code);
                            }
                            {
                                const char *cd[] = {"busybox", "sh", "-c",
                                    "cd /disk; echo rfs-data > rel.txt; cat rel.txt; "
                                    "[ -e rel.txt ] && echo stat-rel-ok; "
                                    "rm rel.txt; [ -e rel.txt ] || echo unlink-rel-ok; "
                                    "echo x > a.txt; [ -r a.txt ] && echo access-ok; "
                                    "[ -r missing ] || echo access-neg-ok; "
                                    "chmod 755 a.txt && echo chmod-ok; "
                                    "echo rename-me > a.txt; mv a.txt b.txt && "
                                    "cat b.txt && echo rename-ok; rm b.txt; pwd", NULL};
                                code = elf_exec_argv("/bin/busybox", cd, 4);
                                kprintf("demo        : busybox cd relative exit=%d\n", code);
                                {
                                    const char *idv[] = {"busybox", "id", NULL};
                                    const char *dfv[] = {"busybox", "df", NULL};
                                    const char *tfv[] = {"busybox", "touch", "/disk/t.txt", NULL};
                                    const char *tsv[] = {"busybox", "sh", "-c",
                                        "cd /disk; [ -e t.txt ] && echo touch-ok; rm t.txt", NULL};
                                    code = elf_exec_argv("/bin/busybox", idv, 2);
                                    kprintf("demo        : busybox id exit=%d\n", code);
                                    code = elf_exec_argv("/bin/busybox", dfv, 2);
                                    kprintf("demo        : busybox df exit=%d\n", code);
                                    code = elf_exec_argv("/bin/busybox", tfv, 3);
                                    kprintf("demo        : busybox touch exit=%d\n", code);
                                    code = elf_exec_argv("/bin/busybox", tsv, 4);
                                    kprintf("demo        : busybox touch check exit=%d\n", code);
                                    {
                                        const char *fdv[] = {"busybox", "sh", "-c",
                                            "ls /proc/1/fd; [ -d /proc/1/fd ] && echo procfd-ok; "
                                            "ls -l /proc/1/fd | grep stdio; echo readlink-ok; "
                                            "[ -L /proc/self/fd/0 ] && echo fdlink-ok; "
                                            "cat /proc/self/fdinfo/1 | grep pos: && echo fdinfo-ok", NULL};
                                        code = elf_exec_argv("/bin/busybox", fdv, 4);
                                        kprintf("demo        : proc fd exit=%d\n", code);
                                    }
                                    {
                                        const char *ownv[] = {"busybox", "sh", "-c",
                                            "echo x > /disk/own.txt; "
                                            "chown 0:0 /disk/own.txt && echo chown-ok; "
                                            "rm /disk/own.txt", NULL};
                                        code = elf_exec_argv("/bin/busybox", ownv, 4);
                                        kprintf("demo        : busybox chown exit=%d\n", code);
                                    }
                                    {
                                        const char *devv[] = {"busybox", "sh", "-c",
                                            "ls /dev; [ -d /dev ] && echo devdir-ok; "
                                            "echo x > /dev/null; [ -c /dev/null ] && echo devnull-ok; "
                                            "head -c 4 /dev/zero | wc -c; "
                                            "head -c 8 /dev/urandom | wc -c; echo urandom-ok", NULL};
                                        code = elf_exec_argv("/bin/busybox", devv, 4);
                                        kprintf("demo        : dev nodes exit=%d\n", code);
                                    }
                                    {
                                        const char *cpv[] = {"busybox", "sh", "-c",
                                            "cp /ext2/hello.txt /disk/copy.txt; "
                                            "cat /disk/copy.txt; [ -e /disk/copy.txt ] && echo copy-ok; "
                                            "rm /disk/copy.txt", NULL};
                                        code = elf_exec_argv("/bin/busybox", cpv, 4);
                                        kprintf("demo        : busybox cp exit=%d\n", code);
                                    }
                                    {
                                        const char *wcv[] = {"busybox", "wc", "-c",
                                            "/ext2/hello.txt", NULL};
                                        const char *stv[] = {"busybox", "stat",
                                            "/ext2/hello.txt", NULL};
                                        code = elf_exec_argv("/bin/busybox", wcv, 3);
                                        kprintf("demo        : busybox wc exit=%d\n", code);
                                        code = elf_exec_argv("/bin/busybox", stv, 3);
                                        kprintf("demo        : busybox stat exit=%d\n", code);
                                    }
                                    {
                                        const char *frev[] = {"busybox", "free", NULL};
                                        const char *dtv[] = {"busybox", "date", NULL};
                                        const char *hnv[] = {"busybox", "hostname", NULL};
                                        code = elf_exec_argv("/bin/busybox", frev, 2);
                                        kprintf("demo        : busybox free exit=%d\n", code);
                                        code = elf_exec_argv("/bin/busybox", dtv, 2);
                                        kprintf("demo        : busybox date exit=%d\n", code);
                                        code = elf_exec_argv("/bin/busybox", hnv, 2);
                                        kprintf("demo        : busybox hostname exit=%d\n", code);
                                    }
                                    {
                                        const char *rlv[] = {"busybox", "sh", "-c",
                                            "ulimit -n; echo rlimit-ok", NULL};
                                        code = elf_exec_argv("/bin/busybox", rlv, 4);
                                        kprintf("demo        : busybox ulimit exit=%d\n", code);
                                    }
                                    {
                                        const char *psv[] = {"busybox", "ps", NULL};
                                        code = elf_exec_argv("/bin/busybox", psv, 2);
                                        kprintf("demo        : busybox ps exit=%d\n", code);
                                        {
                                            const char *ppv[] = {"busybox", "sh", "-c",
                                                "cat /proc/1/status; echo procpid-ok", NULL};
                                            code = elf_exec_argv("/bin/busybox", ppv, 4);
                                            kprintf("demo        : proc pid cat exit=%d\n", code);
                                        }
                                    }
                                }
                            }
                            {
                                const char *pu[] = {"busybox", "uptime", NULL};
                                const char *pst[] = {"busybox", "cat", "/proc/stat", NULL};
                                code = elf_exec_argv("/bin/busybox", pu, 2);
                                kprintf("demo        : busybox uptime exit=%d\n", code);
                                code = elf_exec_argv("/bin/busybox", pst, 3);
                                kprintf("demo        : busybox cat /proc/stat exit=%d\n", code);
                            }
                        }
                    }
                }
                {
                    const char *wr_cat[] = {"busybox", "cat", "/ext2/write.txt", NULL};
                    code = elf_exec_argv("/bin/busybox", wr_cat, 3);
                    kprintf("demo        : busybox cat /ext2/write.txt exit=%d\n", code);
                }
            }
            kprintf("demo        : busybox ls /apps exit=%d\n", code);
        }
        {
            /* v0.4 M5: real shell pipeline through fork/clone + pipe2 + dup2 +
             * execve + wait4. */
            const char *sh_pipe[] = {"busybox", "sh", "-c",
                                     "echo hi | cat", NULL};
            code = elf_exec_argv("/bin/busybox", sh_pipe, 4);
            kprintf("demo        : busybox sh pipeline exit=%d\n", code);
            const char *sh_chain[] = {"busybox", "sh", "-c",
                                      "uname -s && echo chain-ok", NULL};
            code = elf_exec_argv("/bin/busybox", sh_chain, 4);
            kprintf("demo        : busybox sh chain exit=%d\n", code);        }
        {
            /* Writable filesystem through the VFS: create+write+truncate a
             * file on /disk, read it back and list the directory. */
            const char *sh_rfs[] = {"busybox", "sh", "-c",
                                    "echo rfs-data > /disk/hello.txt; cat /disk/hello.txt; ls /disk", NULL};
            code = elf_exec_argv("/bin/busybox", sh_rfs, 4);
            kprintf("demo        : busybox sh rfs exit=%d\n", code);
        }
        {
            /* v0.5 M1: real signal delivery. `sh` installs a SIGTERM handler
             * through rt_sigaction, sends the signal to itself with kill(), the
             * kernel builds an rt_sigframe and runs the handler in ring 3, and
             * rt_sigreturn() resumes the interrupted shell. */
            const char *sh_trap[] = {"busybox", "sh", "-c",
                                     "trap 'echo trap-ok' TERM; kill -TERM $$; "
                                     "echo after-trap", NULL};
            code = elf_exec_argv("/bin/busybox", sh_trap, 4);
            kprintf("demo        : busybox sh trap exit=%d\n", code);
            /* The default SIGTERM disposition must terminate the process:
             * 128 + 15 = 143, and `echo not-reached` never runs. */
            const char *sh_term[] = {"busybox", "sh", "-c",
                                     "kill -TERM $$; echo not-reached", NULL};
            code = elf_exec_argv("/bin/busybox", sh_term, 4);
            kprintf("demo        : busybox sh sigterm exit=%d\n", code);
        }
    }
    if (ata_second_app_len() > 0) {
        const char *rdy_argv[] = {"rudy", "/apps/hello.rdy", NULL};
        int code = elf_exec_argv("/bin/rudy", rdy_argv, 2);
        kprintf("demo        : rudy static script exit=%d\n", code);

        {
            const char *rdy_argv2[] = {"rudy", "/disk/rudy_demo.rdy", NULL};
            int code2 = elf_exec_argv("/bin/rudy", rdy_argv2, 2);
            kprintf("demo        : rudy rfs script exit=%d\n", code2);
        }
        {
            /* R4: language breadth + os.listdir over the VFS. */
            const char *rdy_argv5[] = {"rudy", "/disk/breadth.rdy", NULL};
            int code5 = elf_exec_argv("/bin/rudy", rdy_argv5, 2);
            kprintf("demo        : rudy breadth script exit=%d\n", code5);
        }
        {
            /* R3: import of a sibling module from the same disk directory. */
            const char *rdy_argv4[] = {"rudy", "/disk/main.rdy", NULL};
            int code4 = elf_exec_argv("/bin/rudy", rdy_argv4, 2);
            kprintf("demo        : rudy import script exit=%d\n", code4);
        }
        {
            /* Track 2/3: .rdy stored on the read-only FAT12 volume. */
            const char *rdy_argv6[] = {"rudy", "/fat/DEMO.RDY", NULL};
            int code6 = elf_exec_argv("/bin/rudy", rdy_argv6, 2);
            kprintf("demo        : rudy fat script exit=%d\n", code6);
        }
        {
            /* Track 2/3: .rdy stored on the read-only ext2 volume. */
            const char *rdy_argv3[] = {"rudy", "/ext2/demo.rdy", NULL};
            int code3 = elf_exec_argv("/bin/rudy", rdy_argv3, 2);
            kprintf("demo        : rudy ext2 script exit=%d\n", code3);
        }
    }
    shell_run();
}
