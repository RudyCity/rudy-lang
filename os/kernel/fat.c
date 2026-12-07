/* Read-only FAT12 driver (see include/fat.h). Single static sector buffer. */
#include "rudyos.h"
#include "fat.h"
#include "fat_image.h"

#define FAT_SECTOR 512u

typedef struct {
    u32 fat_lba;        /* absolute LBA of FAT #1 */
    u32 root_lba;       /* absolute LBA of the root directory */
    u32 root_entries;
    u32 data_lba;       /* absolute LBA of cluster 2 */
    u32 sectors_per_fat;
} FatFs;

static FatFs g_fat;
static int g_ready;
static u8 g_sec[FAT_SECTOR];

static u16 rd16(const u8 *p) { return (u16)(p[0] | (p[1] << 8)); }
static u32 rd32(const u8 *p)
{
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

int fat_mount(void)
{
    u32 base = FS_FAT_LBA;
    u32 root_sec, data_sec;

    if (FS_FAT_LBA == 0 || FS_FAT_SECTORS == 0) return -1;
    if (ata_read_sectors(base, 1, g_sec) != 0) return -1;
    if (g_sec[510] != 0x55 || g_sec[511] != 0xAA) return -1;
    if (rd16(g_sec + 11) != FAT_SECTOR) return -1;
    g_fat.sectors_per_fat = rd16(g_sec + 22);
    g_fat.root_entries = rd16(g_sec + 17);
    root_sec = rd16(g_sec + 14) + g_sec[16] * g_fat.sectors_per_fat;
    data_sec = root_sec + (g_fat.root_entries * 32u + FAT_SECTOR - 1) / FAT_SECTOR;
    g_fat.fat_lba = base + rd16(g_sec + 14);
    g_fat.root_lba = base + root_sec;
    g_fat.data_lba = base + data_sec;
    if (g_fat.sectors_per_fat == 0 || g_fat.root_entries == 0) return -1;
    g_ready = 1;
    return 0;
}

int fat_ready(void) { return g_ready; }

static int fat_next_cluster(u32 cluster)
{
    u32 fat_off = cluster + cluster / 2;
    u32 sector = g_fat.fat_lba + fat_off / FAT_SECTOR;
    u32 off = fat_off % FAT_SECTOR;
    u16 v;
    if (ata_read_sectors(sector, 1, g_sec) != 0) return -1;
    v = (u16)(g_sec[off] | (g_sec[off + 1] << 8));
    return (cluster & 1) ? (int)(v >> 4) : (int)(v & 0x0FFF);
}

/* Format a directory entry into "NAME.EXT" (upper-case, trimmed). */
static void entry_name(const u8 *e, char *out, u32 cap)
{
    u32 i, n = 0;
    for (i = 0; i < 8 && n + 1 < cap; i++) {
        if (e[i] == ' ') break;
        out[n++] = (char)e[i];
    }
    if (e[8] != ' ' && n + 1 < cap) {
        out[n++] = '.';
        for (i = 8; i < 11 && n + 1 < cap; i++) {
            if (e[i] == ' ') break;
            out[n++] = (char)e[i];
        }
    }
    out[n] = 0;
}

/* Normalise an input name to 11-byte 8.3: "hello.txt" -> "HELLO   TXT". */
static int make_83(const char *in, u8 out[11])
{
    u32 i = 0, base = 0, ext = 0;
    int in_ext = 0;
    for (i = 0; i < 11; i++) out[i] = ' ';
    for (i = 0; in[i] != 0; i++) {
        char c = in[i];
        if (c == '/') return -1;
        if (c == '.') { in_ext = 1; continue; }
        if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
        if (in_ext) {
            if (ext >= 3) return -1;
            out[8 + ext++] = (u8)c;
        } else {
            if (base >= 8) return -1;
            out[base++] = (u8)c;
        }
    }
    return (base == 0) ? -1 : 0;
}

int fat_lookup(const char *name83, u32 *cluster_out, u32 *size_out)
{
    u8 want[11];
    u32 i, esectors;
    if (!g_ready) return -1;
    if (make_83(name83, want) != 0) return -1;
    esectors = (g_fat.root_entries * 32u + FAT_SECTOR - 1) / FAT_SECTOR;
    for (i = 0; i < esectors; i++) {
        u32 j;
        if (ata_read_sectors(g_fat.root_lba + i, 1, g_sec) != 0) return -1;
        for (j = 0; j < FAT_SECTOR / 32; j++) {
            const u8 *e = g_sec + j * 32;
            if (e[0] == 0x00) return -1;           /* end of directory */
            if (e[0] == 0xE5) continue;            /* deleted */
            if ((e[11] & 0x0F) == 0x0F) continue;  /* LFN entry */
            if (e[11] & 0x08) continue;            /* volume label */
            if (memcmp(e, want, 11) == 0) {
                if (cluster_out) *cluster_out = rd16(e + 26);
                if (size_out) *size_out = rd32(e + 28);
                return 0;
            }
        }
    }
    return -1;
}

int fat_read(u32 cluster, u64 offset, void *dst, u32 len, u32 size)
{
    u8 *out = (u8 *)dst;
    u32 done = 0;
    if (!g_ready || dst == NULL) return -1;
    if (offset >= size) return 0;
    if (offset + len > size) len = (u32)(size - offset);
    while (done < len) {
        u64 pos = offset + done;
        u32 idx = (u32)(pos / FAT_SECTOR);
        u32 off = (u32)(pos % FAT_SECTOR);
        u32 chunk = FAT_SECTOR - off;
        u32 c = cluster, k;
        if (chunk > len - done) chunk = len - done;
        for (k = 0; k < idx; k++) {
            int n = fat_next_cluster(c);
            if (n < 0 || n == 0 || n >= 0xFF8) return (int)done;
            c = (u32)n;
        }
        if (ata_read_sectors(g_fat.data_lba + (c - 2), 1, g_sec) != 0)
            return (int)done;
        memcpy(out + done, g_sec + off, chunk);
        done += chunk;
    }
    return (int)done;
}

int fat_readdir(u32 index, char *name_out, u32 cap, u32 *size_out)
{
    u32 i, esectors, seen = 0;
    u32 per = FAT_SECTOR / 32;
    if (!g_ready) return -1;
    esectors = (g_fat.root_entries * 32u + FAT_SECTOR - 1) / FAT_SECTOR;
    for (i = 0; i < esectors; i++) {
        u32 j;
        if (ata_read_sectors(g_fat.root_lba + i, 1, g_sec) != 0) return -1;
        for (j = 0; j < per; j++) {
            const u8 *e = g_sec + j * 32;
            if (e[0] == 0x00) return -1;
            if (e[0] == 0xE5) continue;
            if ((e[11] & 0x0F) == 0x0F) continue;
            if (e[11] & 0x08) continue;
            if (e[11] & 0x10) continue;            /* no subdirectories */
            if (seen == index) {
                if (name_out && cap) entry_name(e, name_out, cap);
                if (size_out) *size_out = rd32(e + 28);
                return 0;
            }
            seen++;
        }
    }
    return -1;
}
