/* RudyOS RFS implementation (see include/rfs.h). */
#include "rudyos.h"
#include "fs_image.h"
#include "rfs.h"

#define SECTOR 512u
#define SB_SECTOR   0u
#define DIR_SECTOR  1u
#define DIR_SECTORS 4u
#define DATA_END    (FS_RFS_SECTORS - 1u)   /* last sector belongs to scratch */

typedef struct {
    char name[RFS_NAME_LEN];
    u32 start;      /* first data sector, relative to FS_RFS_LBA */
    u32 sectors;    /* allocated sectors */
    u32 size;       /* byte size */
    u32 used;
} __attribute__((packed)) RfsEntry;

typedef struct {
    u32 magic;
    u32 version;
    u32 next_data;  /* relative sector for the next allocation */
    u32 entries;    /* RFS_MAX_FILES */
} __attribute__((packed)) RfsSuper;

static int  g_mounted;
static u32  g_next_data;
static RfsEntry g_dir[RFS_MAX_FILES];
static u8   g_sec[SECTOR];

static void sb_flush(void)
{
    RfsSuper sb;
    memset(&sb, 0, sizeof(sb));
    sb.magic = RFS_MAGIC;
    sb.version = 1;
    sb.next_data = g_next_data;
    sb.entries = RFS_MAX_FILES;
    memset(g_sec, 0, SECTOR);
    memcpy(g_sec, &sb, sizeof(sb));
    (void)ata_write_sectors(FS_RFS_LBA + SB_SECTOR, 1, g_sec);
}

static void dir_flush(void)
{
    u32 s;
    for (s = 0; s < DIR_SECTORS; s++) {
        u32 base = s * (SECTOR / sizeof(RfsEntry));
        u32 i;
        memset(g_sec, 0, SECTOR);
        for (i = 0; i < SECTOR / sizeof(RfsEntry); i++) {
            u32 idx = base + i;
            if (idx >= RFS_MAX_FILES) break;
            memcpy(g_sec + i * sizeof(RfsEntry), &g_dir[idx], sizeof(RfsEntry));
        }
        (void)ata_write_sectors(FS_RFS_LBA + DIR_SECTOR + s, 1, g_sec);
    }
}

int rfs_format(void)
{
    memset(g_dir, 0, sizeof(g_dir));
    g_next_data = RFS_FIRST_DATA;
    sb_flush();
    dir_flush();
    g_mounted = 1;
    return 0;
}

int rfs_mount(void)
{
    RfsSuper sb;
    u32 s;

    if (FS_RFS_LBA == 0 || FS_RFS_SECTORS == 0) return -1;
    if (ata_read_sectors(FS_RFS_LBA + SB_SECTOR, 1, g_sec) != 0) return -1;
    memcpy(&sb, g_sec, sizeof(sb));
    if (sb.magic != RFS_MAGIC || sb.entries != RFS_MAX_FILES ||
        sb.next_data < RFS_FIRST_DATA || sb.next_data >= DATA_END) {
        return rfs_format();
    }
    g_next_data = sb.next_data;
    memset(g_dir, 0, sizeof(g_dir));
    for (s = 0; s < DIR_SECTORS; s++) {
        u32 i;
        u32 base = s * (SECTOR / sizeof(RfsEntry));
        if (ata_read_sectors(FS_RFS_LBA + DIR_SECTOR + s, 1, g_sec) != 0) return -1;
        for (i = 0; i < SECTOR / sizeof(RfsEntry); i++) {
            u32 idx = base + i;
            if (idx >= RFS_MAX_FILES) break;
            memcpy(&g_dir[idx], g_sec + i * sizeof(RfsEntry), sizeof(RfsEntry));
            g_dir[idx].name[RFS_NAME_LEN - 1] = 0;
        }
    }
    g_mounted = 1;
    return 0;
}

int rfs_lookup(const char *name, u32 *idx)
{
    u32 i;
    if (!g_mounted || name == NULL || name[0] == 0) return -2;
    for (i = 0; i < RFS_MAX_FILES; i++) {
        if (g_dir[i].used && !strcmp(g_dir[i].name, name)) {
            if (idx) *idx = i;
            return 0;
        }
    }
    return -2;                                  /* ENOENT */
}

int rfs_open(const char *name, int create, int truncate, u32 *idx)
{
    u32 i;
    if (!g_mounted) return -5;                  /* EIO */
    if (rfs_lookup(name, idx) == 0) {
        if (truncate) {
            g_dir[*idx].size = 0;
            g_dir[*idx].sectors = 0;
            g_dir[*idx].start = 0;
            dir_flush();
        }
        return 0;
    }
    if (!create) return -2;                     /* ENOENT */
    for (i = 0; i < RFS_MAX_FILES; i++) {
        if (!g_dir[i].used) {
            memset(&g_dir[i], 0, sizeof(RfsEntry));
            strncpy(g_dir[i].name, name, RFS_NAME_LEN - 1);
            g_dir[i].used = 1;
            if (idx) *idx = i;
            dir_flush();
            return 0;
        }
    }
    return -24;                                 /* ENFILE */
}

int rfs_unlink(const char *name)
{
    u32 idx;
    if (rfs_lookup(name, &idx) != 0) return -2;
    g_dir[idx].used = 0;
    g_dir[idx].size = 0;
    g_dir[idx].sectors = 0;
    g_dir[idx].start = 0;
    g_dir[idx].name[0] = 0;
    dir_flush();
    return 0;
}

int rfs_readdir(u32 index, char *name, u32 cap, u32 *size)
{
    u32 i, seen = 0;
    if (!g_mounted) return -5;
    for (i = 0; i < RFS_MAX_FILES; i++) {
        if (!g_dir[i].used) continue;
        if (seen == index) {
            if (name != NULL && cap > 0) {
                strncpy(name, g_dir[i].name, cap - 1);
                name[cap - 1] = 0;
            }
            if (size) *size = g_dir[i].size;
            return 0;
        }
        seen++;
    }
    return -1;
}

u64 rfs_size(u32 idx)
{
    if (!g_mounted || idx >= RFS_MAX_FILES || !g_dir[idx].used) return 0;
    return (u64)g_dir[idx].size;
}

/* Grow the contiguous extent of entry `idx` so it covers `need` sectors. */
static int rfs_extend(u32 idx, u32 need)
{
    RfsEntry *e = &g_dir[idx];
    if (need <= e->sectors) return 0;
    if (e->sectors == 0) {
        if (need > DATA_END - g_next_data) return -28;   /* ENOSPC */
        e->start = g_next_data;
        e->sectors = need;
        g_next_data += need;
        dir_flush();
        sb_flush();
        return 0;
    }
    if (e->start + e->sectors != g_next_data) return -28;
    if (need - e->sectors > DATA_END - g_next_data) return -28;
    g_next_data += need - e->sectors;
    e->sectors = need;
    dir_flush();
    sb_flush();
    return 0;
}

int rfs_read(u32 idx, u64 off, void *dst, u32 len)
{
    RfsEntry *e;
    u8 *out = (u8 *)dst;
    u32 done = 0;
    if (!g_mounted || idx >= RFS_MAX_FILES || !g_dir[idx].used) return -9;
    e = &g_dir[idx];
    if (off >= e->size) return 0;
    if (off + len > e->size) len = (u32)(e->size - off);
    while (done < len) {
        u64 pos = off + done;
        u32 sec = e->start + (u32)(pos / SECTOR);
        u32 in = (u32)(pos % SECTOR);
        u32 chunk = SECTOR - in;
        if (chunk > len - done) chunk = len - done;
        if (ata_read_sectors(FS_RFS_LBA + sec, 1, g_sec) != 0) return -5;
        memcpy(out + done, g_sec + in, chunk);
        done += chunk;
    }
    return (int)done;
}

int rfs_write(u32 idx, u64 off, const void *src, u32 len)
{
    RfsEntry *e;
    const u8 *in = (const u8 *)src;
    u32 done = 0;
    u32 need;
    if (!g_mounted || idx >= RFS_MAX_FILES || !g_dir[idx].used) return -9;
    e = &g_dir[idx];
    if (off > e->size) return -22;                 /* no sparse writes via VFS */
    need = (u32)((off + len + SECTOR - 1) / SECTOR);
    if (rfs_extend(idx, need) != 0) return -28;
    while (done < len) {
        u64 pos = off + done;
        u32 sec = e->start + (u32)(pos / SECTOR);
        u32 inb = (u32)(pos % SECTOR);
        u32 chunk = SECTOR - inb;
        if (chunk > len - done) chunk = len - done;
        if (ata_read_sectors(FS_RFS_LBA + sec, 1, g_sec) != 0) return -5;
        memcpy(g_sec + inb, in + done, chunk);
        if (ata_write_sectors(FS_RFS_LBA + sec, 1, g_sec) != 0) return -5;
        done += chunk;
    }
    if (off + len > e->size) {
        e->size = (u32)(off + len);
        dir_flush();

    }
    return (int)done;
}
