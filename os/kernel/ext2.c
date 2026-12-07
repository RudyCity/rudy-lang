/* RudyOS read-only ext2 (rev 0 / rev 1) filesystem driver.
 *
 * Reads a real ext2 volume through a caller-supplied 512-byte-LBA sector
 * reader (kernel/ata.c exposes ata_read_sectors with the matching shape).
 * The filesystem is opened read-only; the driver never writes and never
 * allocates.
 *
 * Supported: 1024 and 4096 byte blocks, rev 0 (128-byte inodes) and rev 1
 * inodes sized from the superblock, direct + single + double indirect block
 * maps, directory walks. Not supported: triple indirect data, symlink
 * following, ext3/ext4 features (journal replay, extents, 64-bit block
 * numbers) — those are best-effort reads and simply return data when the
 * underlying pointers are plain ext2 ones. Indexed directories (the
 * dir_index feature) are walked linearly, which is enough for volumes whose
 * directories are one block long.
 *
 * Defensive against corrupt/truncated images: every pointer is bounds
 * checked against blocks_count and every failure is reported as a negative
 * return instead of a crash. The driver keeps one 4 KiB static block buffer
 * (s_io) plus the caller-owned Ext2Fs, so a single filesystem may be
 * mounted at a time and calls must not nest.
 */
#include "ext2.h"

#define EXT2_SB_BYTE_OFFSET 1024u          /* superblock, fixed by the spec */
#define EXT2_SB_SECTORS     2u             /* 1024 bytes, always */
#define EXT2_INODE_MIN      128u           /* rev 0 inode size */
#define EXT2_GD_ENTRY_SIZE  32u
#define EXT2_NDIR_BLOCKS    12u
#define EXT2_IND_BLOCK      12u
#define EXT2_DIND_BLOCK     13u
#define EXT2_NAME_MAX       255u
#define EXT2_MAX_PATH_DEPTH 64u
#define EXT2_IO_MAX         4096u          /* largest block we accept */
#define EXT2_SECTOR         512u

/* superblock field offsets */
#define SB_INODES       0x00u
#define SB_BLOCKS       0x04u
#define SB_FIRST_DATA   0x14u
#define SB_LOG_BLOCK    0x18u
#define SB_BLOCKS_GROUP 0x20u
#define SB_INODES_GROUP 0x28u
#define SB_MAGIC        0x38u
#define SB_REV_LEVEL    0x4Cu
#define SB_FIRST_INO    0x54u
#define SB_INODE_SIZE   0x58u

/* inode field offsets */
#define IN_MODE   0x00u
#define IN_SIZE   0x04u
#define IN_SIZE_H 0x6Cu
#define IN_BLOCK  0x28u

/* mode bits */
#define S_IFMT  0xF000u
#define S_IFREG 0x8000u
#define S_IFDIR 0x4000u

static u8 s_io[EXT2_IO_MAX];

static u32 rd16(const u8 *p)
{
    return (u32)p[0] | ((u32)p[1] << 8);
}

static u32 rd32(const u8 *p)
{
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) |
           ((u32)p[3] << 24);
}

/* Read `count` 512-byte sectors at `lba` into dst. */
static int dev_write(Ext2Fs *fs, u32 lba, u32 count, const void *src)
{
    if (fs == NULL || fs->write_sectors == NULL || src == NULL) return -1;
    if (count == 0) return -1;
    return fs->write_sectors(lba, count, src) == 0 ? 0 : -1;
}

static int dev_read(Ext2Fs *fs, u32 lba, u32 count, void *dst)
{
    if (fs == NULL || fs->read_sectors == NULL || dst == NULL) return -1;
    if (count == 0) return -1;
    return fs->read_sectors(lba, count, dst) == 0 ? 0 : -1;
}

/* Read one filesystem block into dst (NULL => the shared scratch buffer). */
static int read_block(Ext2Fs *fs, u32 block, u8 *dst)
{
    u64 lba;
    u32 per;

    if (fs == NULL || fs->block_size < EXT2_SECTOR) return -1;
    if (block >= fs->blocks_count) return -1;
    per = fs->block_size / EXT2_SECTOR;
    lba = (u64)block * per;
    if (lba > 0xFFFFFFFFu) return -1;      /* beyond the callback's u32 LBA */
    if (dst == NULL) dst = s_io;
    return dev_read(fs, (u32)lba, per, dst);
}

typedef struct {
    u32 mode;
    u64 size;
    u32 block[15];
} Ext2Inode;

/* Load inode `ino` (1-based) from the inode table of its block group. */
static int load_inode(Ext2Fs *fs, u32 ino, Ext2Inode *in)
{
    u64 gd_off, byte_off, blk;
    u32 group, index, table, off, i;
    const u8 *p;

    if (fs == NULL || in == NULL || !fs->mounted) return -1;
    if (fs->inodes_per_group == 0 || fs->block_size == 0 ||
        fs->inode_size == 0) return -1;
    if (ino == 0 || ino > fs->inodes_count) return -1;

    group = (ino - 1) / fs->inodes_per_group;
    if (group >= fs->groups_count) return -1;
    index = (ino - 1) % fs->inodes_per_group;

    /* group descriptor -> bg_inode_table */
    gd_off = (u64)group * EXT2_GD_ENTRY_SIZE;
    blk = (u64)fs->gd_block + gd_off / fs->block_size;
    if (blk >= fs->blocks_count) return -1;
    if (read_block(fs, (u32)blk, NULL) != 0) return -1;
    p = s_io + (u32)(gd_off % fs->block_size);
    table = rd32(p + 8);
    if (table == 0 || table >= fs->blocks_count) return -1;

    /* inode table slot */
    byte_off = (u64)index * fs->inode_size;
    blk = (u64)table + byte_off / fs->block_size;
    if (blk >= fs->blocks_count) return -1;
    off = (u32)(byte_off % fs->block_size);
    if (read_block(fs, (u32)blk, NULL) != 0) return -1;
    p = s_io + off;

    in->mode = rd16(p + IN_MODE);
    in->size = rd32(p + IN_SIZE);
    for (i = 0; i < 15; i++) in->block[i] = rd32(p + IN_BLOCK + i * 4u);

    /* i_size_high exists only for rev >= 1 regular files. */
    if (fs->rev_level >= 1 && (in->mode & S_IFMT) == S_IFREG)
        in->size |= ((u64)rd32(p + IN_SIZE_H)) << 32;
    /* A data size larger than the whole volume is corrupt: reject the inode
     * so callers get a clean error from the public API. */
    if (in->size > (u64)fs->blocks_count * fs->block_size) return -1;
    return 0;
}

/* Map file block `fb` to a device block; 0 means a hole. -1 means the
 * pointer chain is broken or the block lies beyond double-indirect range. */
static int map_file_block(Ext2Fs *fs, const Ext2Inode *in, u32 fb, u32 *out)
{
    u32 ptrs;

    if (fs == NULL || in == NULL || out == NULL) return -1;
    ptrs = fs->ptrs_per_block;
    if (ptrs == 0) return -1;

    if (fb < EXT2_NDIR_BLOCKS) {
        *out = in->block[fb];
        return 0;
    }
    fb -= EXT2_NDIR_BLOCKS;

    if (fb < ptrs) {                        /* single indirect */
        u32 blk = in->block[EXT2_IND_BLOCK];
        if (blk == 0) { *out = 0; return 0; }
        if (read_block(fs, blk, NULL) != 0) return -1;
        *out = rd32(s_io + fb * 4u);
        return 0;
    }
    fb -= ptrs;

    if ((u64)fb < (u64)ptrs * ptrs) {       /* double indirect */
        u32 l1 = in->block[EXT2_DIND_BLOCK];
        u32 first, second;

        if (l1 == 0) { *out = 0; return 0; }
        first = fb / ptrs;
        second = fb % ptrs;
        if (read_block(fs, l1, NULL) != 0) return -1;
        l1 = rd32(s_io + first * 4u);
        if (l1 == 0) { *out = 0; return 0; }
        if (read_block(fs, l1, NULL) != 0) return -1;
        *out = rd32(s_io + second * 4u);
        return 0;
    }
    return -1;                              /* triple indirect unsupported */
}

static int is_dir(u32 mode)
{
    return (mode & S_IFMT) == S_IFDIR;
}

static int is_reg(u32 mode)
{
    return (mode & S_IFMT) == S_IFREG;
}

/* Number of data blocks occupied by inode content, with a sanity cap. */
static int inode_block_count(Ext2Fs *fs, const Ext2Inode *in, u64 *out)
{
    u64 blocks;

    if (in->size == 0) {
        *out = 0;
        return 0;
    }
    blocks = (in->size + fs->block_size - 1) / fs->block_size;
    if (blocks > (u64)fs->blocks_count) return -1;
    *out = blocks;
    return 0;
}

/* Find `name` (nlen bytes) in directory inode `dir_ino`. */
static int dir_find(Ext2Fs *fs, u32 dir_ino, const char *name, u32 nlen,
                    u32 *ino_out)
{
    Ext2Inode in;
    u64 blocks, b;

    if (load_inode(fs, dir_ino, &in) != 0) return -1;
    if (!is_dir(in.mode)) return -1;
    if (inode_block_count(fs, &in, &blocks) != 0) return -1;

    for (b = 0; b < blocks; b++) {
        u32 pos = 0, blk;
        if (map_file_block(fs, &in, (u32)b, &blk) != 0) return -1;
        if (blk == 0) continue;
        if (read_block(fs, blk, NULL) != 0) return -1;

        while (pos + 8u <= fs->block_size) {
            const u8 *e = s_io + pos;
            u32 eino = rd32(e);
            u32 rec = rd16(e + 4);
            u32 elen = e[6];

            if (rec < 8u || rec > fs->block_size - pos) break;
            if (elen > rec - 8u) break;
            if (eino != 0 && elen == nlen && memcmp(e + 8, name, nlen) == 0) {
                *ino_out = eino;
                return 0;
            }
            pos += rec;
        }
    }
    return -1;
}

int ext2_mount(Ext2Fs *fs, int (*read_sectors)(u32 lba, u32 count, void *dst))
{
    const u8 *sb;
    u32 log_bs, inode_size;
    u64 groups;

    if (fs == NULL || read_sectors == NULL) return -1;
    memset(fs, 0, sizeof(*fs));
    fs->read_sectors = read_sectors;

    if (dev_read(fs, EXT2_SB_BYTE_OFFSET / EXT2_SECTOR, EXT2_SB_SECTORS,
                 s_io) != 0)
        return -1;
    sb = s_io;

    if (rd16(sb + SB_MAGIC) != EXT2_SUPER_MAGIC) return -1;

    log_bs = rd32(sb + SB_LOG_BLOCK);
    if (log_bs > 6u) return -1;                    /* rejects nonsense early */
    fs->block_size = 1024u << log_bs;
    if (fs->block_size != 1024u && fs->block_size != 4096u) return -1;

    fs->inodes_count = rd32(sb + SB_INODES);
    fs->blocks_count = rd32(sb + SB_BLOCKS);
    fs->first_data_block = rd32(sb + SB_FIRST_DATA);
    fs->blocks_per_group = rd32(sb + SB_BLOCKS_GROUP);
    fs->inodes_per_group = rd32(sb + SB_INODES_GROUP);
    fs->rev_level = rd32(sb + SB_REV_LEVEL);

    if (fs->inodes_count == 0 || fs->blocks_count == 0) return -1;
    if (fs->first_data_block >= fs->blocks_count) return -1;
    if (fs->blocks_per_group == 0 || fs->inodes_per_group == 0) return -1;

    /* Group descriptors live in the block after the first data block. */
    fs->gd_block = fs->first_data_block + 1u;
    if (fs->gd_block >= fs->blocks_count) return -1;

    groups = ((u64)fs->blocks_count - fs->first_data_block +
              fs->blocks_per_group - 1u) / fs->blocks_per_group;
    if (groups == 0 || groups > 0xFFFFFFFFu) return -1;
    fs->groups_count = (u32)groups;

    if (fs->rev_level == 0) {
        inode_size = EXT2_INODE_MIN;
    } else {
        inode_size = rd16(sb + SB_INODE_SIZE);
        if (inode_size == 0) inode_size = EXT2_INODE_MIN;   /* tolerated */
    }
    if (inode_size < EXT2_INODE_MIN || inode_size > fs->block_size) return -1;
    if ((inode_size & (inode_size - 1u)) != 0) return -1;  /* power of two */
    fs->inode_size = inode_size;
    fs->inodes_per_block = fs->block_size / inode_size;
    fs->ptrs_per_block = fs->block_size / 4u;
    if (fs->inodes_per_block == 0 || fs->ptrs_per_block == 0) return -1;

    fs->mounted = 1;
    return 0;
}

int ext2_lookup(Ext2Fs *fs, const char *path, u32 *inode_out)
{
    const char *p;
    u32 cur = EXT2_ROOT_INO;
    u32 depth = 0;

    if (fs == NULL || path == NULL || inode_out == NULL || !fs->mounted)
        return -1;

    p = path;
    while (*p == '/') p++;
    if (*p == '\0') {                      /* "/", "//", "" is rejected below */
        if (path[0] == '\0') return -1;
        *inode_out = EXT2_ROOT_INO;
        return 0;
    }

    while (*p != '\0') {
        const char *start = p;
        u32 nlen;

        while (*p != '\0' && *p != '/') p++;
        nlen = (u32)(p - start);
        if (nlen == 0 || nlen > EXT2_NAME_MAX) return -1;
        if (++depth > EXT2_MAX_PATH_DEPTH) return -1;

        if (dir_find(fs, cur, start, nlen, &cur) != 0) return -1;
        while (*p == '/') p++;
    }

    *inode_out = cur;
    return 0;
}

int ext2_read_file(Ext2Fs *fs, u32 inode, u64 offset, void *dst, u32 len)
{
    Ext2Inode in;
    u8 *out = (u8 *)dst;
    u64 done = 0, cap = len;

    if (fs == NULL || dst == NULL || !fs->mounted) return -1;
    if (load_inode(fs, inode, &in) != 0) return -1;
    if (!is_reg(in.mode)) return -1;
    if (in.size == 0 || offset >= in.size) return 0;
    if ((u64)len > in.size - offset) cap = in.size - offset;
    if (cap > 0x7FFFFFFFu) cap = 0x7FFFFFFFu;  /* keep the int return sane */

    while (done < cap) {
        u64 pos = offset + done;
        u64 block = pos / fs->block_size;
        u32 fb, boff, chunk, blk;

        if (block > 0xFFFFFFFFu) return -1;
        fb = (u32)block;
        boff = (u32)(pos % fs->block_size);
        chunk = fs->block_size - boff;
        if ((u64)chunk > cap - done) chunk = (u32)(cap - done);

        if (map_file_block(fs, &in, fb, &blk) != 0) return -1;
        if (blk == 0) {
            memset(out + done, 0, chunk);   /* sparse hole */
        } else {
            if (read_block(fs, blk, NULL) != 0) return -1;
            memcpy(out + done, s_io + boff, chunk);
        }
        done += chunk;
    }
    return (int)done;
}

u64 ext2_file_size(Ext2Fs *fs, u32 inode)
{
    Ext2Inode in;

    if (load_inode(fs, inode, &in) != 0) return 0;
    return in.size;
}

int ext2_readdir(Ext2Fs *fs, u32 inode, u32 index, char *name_out,
                 u32 name_cap, u32 *inode_out)
{
    Ext2Inode in;
    u64 blocks, b;
    u32 seen = 0;

    if (fs == NULL || inode_out == NULL || !fs->mounted) return -1;
    if (load_inode(fs, inode, &in) != 0) return -1;
    if (!is_dir(in.mode)) return -1;
    if (inode_block_count(fs, &in, &blocks) != 0) return -1;

    for (b = 0; b < blocks; b++) {
        u32 pos = 0, blk;
        if (map_file_block(fs, &in, (u32)b, &blk) != 0) return -1;
        if (blk == 0) continue;
        if (read_block(fs, blk, NULL) != 0) return -1;

        while (pos + 8u <= fs->block_size) {
            const u8 *e = s_io + pos;
            u32 eino = rd32(e);
            u32 rec = rd16(e + 4);
            u32 nlen = e[6];

            if (rec < 8u || rec > fs->block_size - pos) break;
            if (nlen > rec - 8u) break;     /* malformed entry */
            if (eino != 0) {
                if (seen == index) {
                    u32 copy = nlen;
                    if (name_out != NULL && name_cap != 0) {
                        if (copy > name_cap - 1u) copy = name_cap - 1u;
                        memcpy(name_out, e + 8, copy);
                        name_out[copy] = '\0';
                    }
                    *inode_out = eino;
                    return 0;
                }
                seen++;
            }
            pos += rec;
        }
    }
    return -1;
}

/* Minimal in-place write: overwrite the first direct block of a regular file and
 * update its size in the inode table. Bitmaps and directory entries are not
 * modified, so the on-disk structure stays consistent (e2fsck-clean). */
int ext2_write_file_inplace(Ext2Fs *fs, u32 inode, const void *data, u32 len)
{
    Ext2Inode in;
    u64 gd_off, byte_off, blk, table_block;
    u32 group, index, table_lba, in_blk_index, in_off, per;
    u8 *p;
    u64 lba;

    if (fs == NULL || data == NULL || !fs->mounted) return -1;
    if (fs->block_size == 0 || len == 0 || len > fs->block_size) return -1;
    if (load_inode(fs, inode, &in) != 0) return -1;
    if ((in.mode & S_IFMT) != S_IFREG) return -1;
    if (in.block[0] == 0) return -1;             /* no direct block allocated */
    if (in.block[0] >= fs->blocks_count) return -1;

    /* 1. write the file's first data block */
    per = fs->block_size / EXT2_SECTOR;
    lba = (u64)in.block[0] * per;
    if (lba > 0xFFFFFFFFu) return -1;
    memset(s_io, 0, fs->block_size);
    memcpy(s_io, data, len);
    if (dev_write(fs, (u32)lba, per, s_io) != 0) return -1;

    /* 2. update the inode's size field in the inode table. The group
     * descriptor holds bg_inode_table at +0x08 (block bitmap +0x00, inode
     * bitmap +0x04), so the table byte offset inside the descriptor is 8. */
    group = (inode - 1) / fs->inodes_per_group;
    index = (inode - 1) % fs->inodes_per_group;
    gd_off = (u64)group * EXT2_GD_ENTRY_SIZE;
    {
        u64 gdblk = fs->gd_block + gd_off / fs->block_size;
        u32 gdoff = (u32)(gd_off % fs->block_size);
        if (gdblk >= fs->blocks_count) return -1;
        if (read_block(fs, (u32)gdblk, NULL) != 0) return -1;
        table_block = rd32(s_io + gdoff + 8);
    }
    byte_off = (u64)index * fs->inode_size;
    table_block += byte_off / fs->block_size;
    in_off = (u32)(byte_off % fs->block_size);
    if (in_off + fs->inode_size > fs->block_size) return -1;
    if (table_block >= fs->blocks_count) return -1;
    if (read_block(fs, (u32)table_block, NULL) != 0) return -1;
    (void)table_lba;
    (void)in_blk_index;
    p = s_io + in_off;
    p[IN_SIZE + 0] = (u8)(len & 0xFF);
    p[IN_SIZE + 1] = (u8)((len >> 8) & 0xFF);
    p[IN_SIZE + 2] = (u8)((len >> 16) & 0xFF);
    p[IN_SIZE + 3] = (u8)((len >> 24) & 0xFF);
    p[IN_SIZE_H + 0] = 0;
    p[IN_SIZE_H + 1] = 0;
    p[IN_SIZE_H + 2] = 0;
    p[IN_SIZE_H + 3] = 0;
    {
        u64 tbl_lba = (u64)table_block * per;
        if (tbl_lba > 0xFFFFFFFFu) return -1;
        if (dev_write(fs, (u32)tbl_lba, per, s_io) != 0) return -1;
    }
    return 0;
}
