/* Minimal ATA PIO driver: loads the app image (real static Linux binaries)
 * from the raw disk into a fixed identity-mapped buffer at APP_IMAGE_ADDR.
 *
 * The disk layout is produced by tools/image.rdy (Rudy), with a byte-identical
 * POSIX bootstrap fallback in tools/image.sh:
 *   LBA 0        boot stage 1
 *   LBA 1..      boot stage 2
 *   LBA 64..     kernel
 *   LBA 2048..   app image (busybox), optional
 *
 * Only the primary master (0x1F0) is supported. 28-bit LBA is enough for the
 * small images we build.
 */
#include "rudyos.h"
#include "app_image.h"
#include "app2_image.h"

#define ATA_DATA     0x1F0
#define ATA_ERROR    0x1F1
#define ATA_SECCOUNT 0x1F2
#define ATA_LBA0     0x1F3
#define ATA_LBA1     0x1F4
#define ATA_LBA2     0x1F5
#define ATA_DRIVE    0x1F6
#define ATA_STATUS   0x1F7
#define ATA_COMMAND  0x1F7
#define ATA_ALTSTAT  0x3F6

#define ST_BSY 0x80
#define ST_DRDY 0x40
#define ST_DRQ 0x08
#define ST_ERR 0x01

#define APP_IMAGE_ADDR 0x0C000000u
#define APP2_IMAGE_ADDR 0x0D000000u

static int g_app_ready = 0;
static u32 g_app_len = 0;
static int g_app2_ready = 0;
static u32 g_app2_len = 0;

u8 inb(u16 port);
u16 inw(u16 port);
void outb(u16 port, u8 val);
void outw(u16 port, u16 val);

static int ata_poll(int want_drq, int timeout)
{
    while (timeout-- > 0) {
        u8 st = inb(ATA_ALTSTAT);
        if (st & ST_BSY) continue;
        if (st & ST_ERR) return -1;
        if (!want_drq) return 0;
        if (st & ST_DRQ) return 0;
    }
    return -1;
}

static int ata_read_sector(u32 lba, void *dst)
{
    u8 *p = (u8 *)dst;
    int i;

    outb(ATA_DRIVE, (u8)(0xE0 | ((lba >> 24) & 0x0F)));
    if (ata_poll(0, 100000) != 0) return -1;

    outb(ATA_SECCOUNT, 1);
    outb(ATA_LBA0, (u8)lba);
    outb(ATA_LBA1, (u8)(lba >> 8));
    outb(ATA_LBA2, (u8)(lba >> 16));
    outb(ATA_COMMAND, 0x20);            /* READ SECTORS */

    if (ata_poll(1, 1000000) != 0) return -1;
    for (i = 0; i < 256; i++) {
        u16 w = inw(ATA_DATA);
        p[i * 2] = (u8)w;
        p[i * 2 + 1] = (u8)(w >> 8);
    }
    return 0;
}

int ata_read_multi(u32 lba, u32 count, void *dst)
{
    u8 *p = (u8 *)dst;
    u32 s;

    if (count == 0 || count > 128) return -1;
    outb(ATA_DRIVE, (u8)(0xE0 | ((lba >> 24) & 0x0F)));
    if (ata_poll(0, 100000) != 0) return -1;
    outb(ATA_SECCOUNT, (u8)count);
    outb(ATA_LBA0, (u8)lba);
    outb(ATA_LBA1, (u8)(lba >> 8));
    outb(ATA_LBA2, (u8)(lba >> 16));
    outb(ATA_COMMAND, 0x20);
    for (s = 0; s < count; s++) {
        int i;
        if (ata_poll(1, 1000000) != 0) return -1;
        for (i = 0; i < 256; i++) {
            u16 w = inw(ATA_DATA);
            p[s * 512u + i * 2] = (u8)w;
            p[s * 512u + i * 2 + 1] = (u8)(w >> 8);
        }
    }
    return 0;
}

int ata_read_sectors(u32 lba, u32 count, void *dst)
{
    u8 *p = (u8 *)dst;
    u32 i;
    for (i = 0; i < count; i++) {
        if (ata_read_sector(lba + i, p + i * 512u) != 0) return -1;
    }
    return 0;
}


/* ------------------------------------------------------------- write path */

static int ata_write_sector(u32 lba, const void *src)
{
    const u8 *p = (const u8 *)src;
    int i;

    outb(ATA_DRIVE, (u8)(0xE0 | ((lba >> 24) & 0x0F)));
    if (ata_poll(0, 100000) != 0) return -1;

    outb(ATA_SECCOUNT, 1);
    outb(ATA_LBA0, (u8)lba);
    outb(ATA_LBA1, (u8)(lba >> 8));
    outb(ATA_LBA2, (u8)(lba >> 16));
    outb(ATA_COMMAND, 0x30);            /* WRITE SECTORS */

    if (ata_poll(1, 1000000) != 0) return -1;
    for (i = 0; i < 256; i++) {
        u16 w = (u16)((u16)p[i * 2] | ((u16)p[i * 2 + 1] << 8));
        outw(ATA_DATA, w);
    }
    outb(ATA_COMMAND, 0xE7);            /* FLUSH CACHE */
    if (ata_poll(0, 1000000) != 0) return -1;
    return 0;
}

int ata_write_sectors(u32 lba, u32 count, const void *src)
{
    const u8 *p = (const u8 *)src;
    u32 i;
    for (i = 0; i < count; i++) {
        if (ata_write_sector(lba + i, p + i * 512u) != 0) return -1;
    }
    return 0;
}
/* Load the optional app image from the disk. Returns image length or 0. */
u32 ata_load_app_image(void)
{
    if (APP_IMAGE_SECTORS == 0) return 0;
    if (ata_read_sectors(APP_IMAGE_LBA, APP_IMAGE_SECTORS,
                         (void *)(usize)APP_IMAGE_ADDR) != 0) {
        kprintf("ata         : app image read failed (lba=%u sectors=%u)\n",
                (unsigned)APP_IMAGE_LBA, (unsigned)APP_IMAGE_SECTORS);
        return 0;
    }
    g_app_ready = 1;
    g_app_len = APP_IMAGE_SECTORS * 512u;
    return g_app_len;
}

/* Second app slot: the static Rudy interpreter, loaded from LBA 8192 into its
 * own fixed buffer so it coexists with the busybox app image. */
u32 ata_load_second_app(void)
{
    if (APP2_IMAGE_SECTORS == 0) return 0;
    if (ata_read_sectors(APP2_IMAGE_LBA, APP2_IMAGE_SECTORS,
                         (void *)(usize)APP2_IMAGE_ADDR) != 0) {
        kprintf("ata         : rudy image read failed (lba=%u sectors=%u)\n",
                (unsigned)APP2_IMAGE_LBA, (unsigned)APP2_IMAGE_SECTORS);
        return 0;
    }
    g_app2_ready = 1;
    g_app2_len = APP2_IMAGE_SECTORS * 512u;
    return g_app2_len;
}

const void *ata_second_app(void)
{
    return g_app2_ready ? (const void *)(usize)APP2_IMAGE_ADDR : NULL;
}

u32 ata_second_app_len(void)
{
    return g_app2_ready ? g_app2_len : 0;
}

const void *ata_app_image(void)
{
    return g_app_ready ? (const void *)(usize)APP_IMAGE_ADDR : NULL;
}

u32 ata_app_image_len(void)
{
    return g_app_ready ? g_app_len : 0;
}

