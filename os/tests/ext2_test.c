/* Host-side unit test for the RudyOS read-only ext2 driver.
 *
 * No external tools and no binary fixture: a minimal but structurally real
 * ext2 image is synthesised in memory (boot block, superblock at byte 1024,
 * group descriptor table, inode table, root + /bin directories and a regular
 * file that spans direct, single-indirect and, for 1 KiB blocks, double-
 * indirect pointers). The image is served through a memory read_sectors()
 * callback, exactly like the kernel will feed it from ATA PIO.
 *
 * Build and run on the host:
 *   gcc -std=c11 -O2 -I os/include os/tests/ext2_test.c os/kernel/ext2.c \
 *       -o /tmp/ext2_test && /tmp/ext2_test
 *
 * Two images are exercised: 1 KiB blocks / rev 0 / 128-byte inodes (also
 * checks that a stray s_inode_size field is ignored for rev 0) and 4 KiB
 * blocks / rev 1 / 256-byte inodes.
 */
#include <stdio.h>
#include <string.h>

#include "ext2.h"

#define IMG_CAP (512u * 1024u)
#define SETUP_INO 11u  /* first non-reserved inode reported in the superblock */

static int g_pass;
static int g_fail;

static void ok(const char *name, int cond)
{
    if (cond) {
        printf("PASS  %s\n", name);
        g_pass++;
    } else {
        printf("FAIL  %s\n", name);
        g_fail++;
    }
}

static void eqi(const char *name, int got, int want)
{
    if (got == want) {
        printf("PASS  %s\n", name);
        g_pass++;
    } else {
        printf("FAIL  %s (got %d, want %d)\n", name, got, want);
        g_fail++;
    }
}

static void eq64(const char *name, u64 got, u64 want)
{
    if (got == want) {
        printf("PASS  %s\n", name);
        g_pass++;
    } else {
        printf("FAIL  %s (got %llu, want %llu)\n", name,
               (unsigned long long)got, (unsigned long long)want);
        g_fail++;
    }
}

/* ------------------------------------------------------------------ */
/* Synthetic image                                                     */
/* ------------------------------------------------------------------ */

typedef struct {
    u32 bs;            /* block size */
    u32 fdb;           /* first_data_block */
    u32 gd_block;      /* group descriptor table */
    u32 itable_block;  /* inode table start */
    u32 itable_blocks;
    u32 root_block;
    u32 bin_block;
    u32 sgl_block;     /* single-indirect pointer block */
    u32 dbl_block;     /* double-indirect first level (0 = unused) */
    u32 dbl2_block;    /* double-indirect second level (0 = unused) */
    u32 data_first;    /* first file data block */
    u32 file_blocks;
    u32 inode_size;
    u32 rev;
    u32 ipg;
    u32 inodes_count;
    u32 bpg;
    u32 total_blocks;
} ImagePlan;

static u8 g_img[IMG_CAP];
static u32 g_img_len;
static ImagePlan g_plan;

/* Destination for ext2_read_file(); the biggest image file is ~278 KiB. */
static u8 g_buf[IMG_CAP];

static void wr16(u8 *p, u32 v)
{
    p[0] = (u8)v;
    p[1] = (u8)(v >> 8);
}

static void wr32(u8 *p, u32 v)
{
    p[0] = (u8)v;
    p[1] = (u8)(v >> 8);
    p[2] = (u8)(v >> 16);
    p[3] = (u8)(v >> 24);
}

static u32 align4(u32 n)
{
    return (n + 3u) & ~3u;
}

/* Deterministic content for byte `i` of file block `fb`. */
static u8 pattern_byte(u32 fb, u32 i)
{
    return (u8)((fb * 131u + i * 7u + 0x3Cu) & 0xFFu);
}

static void put_inode(u32 ino, u32 mode, u32 size_lo, u32 links,
                      const u32 blk[15])
{
    const ImagePlan *pl = &g_plan;
    u8 *p = g_img + pl->itable_block * pl->bs + (ino - 1u) * pl->inode_size;
    u32 i;

    wr16(p + 0x00, mode);           /* i_mode */
    wr16(p + 0x1A, links);          /* i_links_count */
    wr32(p + 0x04, size_lo);        /* i_size */
    wr32(p + 0x1C, 0);              /* i_blocks (unused for regular files) */
    wr32(p + 0x20, 0);              /* i_flags */
    for (i = 0; i < 15u; i++) wr32(p + 0x28 + i * 4u, blk[i]);
}

static void dir_put(u8 *blk, u32 bs, const char *const *names,
                    const u32 *inos, const u8 *types, u32 n)
{
    u32 off = 0, i;

    for (i = 0; i < n; i++) {
        u32 nlen = (u32)strlen(names[i]);
        u32 rec = (i + 1u == n) ? (bs - off) : align4(8u + nlen);
        u8 *e = blk + off;

        wr32(e, inos[i]);
        wr16(e + 4, rec);
        e[6] = (u8)nlen;
        e[7] = types[i];
        memcpy(e + 8, names[i], nlen);
        off += rec;
    }
}

static void build_image(u32 bs)
{
    static const char *const root_names[3] = { ".", "..", "bin" };
    static const u32 root_inos[3] = { 2u, 2u, 3u };
    static const u8 root_types[3] = { 2u, 2u, 2u };
    static const char *const bin_names[3] = { ".", "..", "app" };
    static const u32 bin_inos[3] = { 3u, 2u, 4u };   /* .. -> root */
    static const u8 bin_types[3] = { 2u, 2u, 1u };

    ImagePlan *pl = &g_plan;
    u8 *sb, *gd;
    u32 total, ptrs, i, fb;

    memset(g_img, 0, sizeof(g_img));
    memset(pl, 0, sizeof(*pl));

    pl->bs = bs;
    pl->fdb = (bs == 1024u) ? 1u : 0u;
    pl->gd_block = pl->fdb + 1u;
    pl->inode_size = (bs == 1024u) ? 128u : 256u;
    pl->rev = (bs == 1024u) ? 0u : 1u;
    pl->ipg = (bs == 1024u) ? 32u : 16u;
    pl->inodes_count = pl->ipg;
    pl->bpg = (bs == 1024u) ? 8192u : 32768u;

    pl->itable_block = pl->gd_block + 1u;
    pl->itable_blocks = (pl->ipg * pl->inode_size + bs - 1u) / bs;
    pl->root_block = pl->itable_block + pl->itable_blocks;
    pl->bin_block = pl->root_block + 1u;

    ptrs = bs / 4u;
    if (bs == 1024u) {
        /* direct + every single-indirect slot + four double-indirect slots */
        pl->file_blocks = 12u + ptrs + 4u;
        pl->sgl_block = pl->bin_block + 1u;
        pl->dbl_block = pl->sgl_block + 1u;
        pl->dbl2_block = pl->dbl_block + 1u;
        pl->data_first = pl->dbl2_block + 1u;
    } else {
        /* 12 direct + four single-indirect slots */
        pl->file_blocks = 16u;
        pl->sgl_block = pl->bin_block + 1u;
        pl->dbl_block = 0;
        pl->dbl2_block = 0;
        pl->data_first = pl->sgl_block + 1u;
    }

    total = pl->data_first + pl->file_blocks;
    pl->total_blocks = total;
    g_img_len = total * bs;

    /* --- superblock at byte offset 1024 --- */
    sb = g_img + 1024u;
    wr32(sb + 0x00, pl->inodes_count);
    wr32(sb + 0x04, total);
    wr32(sb + 0x08, 0);
    wr32(sb + 0x0C, 0);
    wr32(sb + 0x10, 0);
    wr32(sb + 0x14, pl->fdb);
    wr32(sb + 0x18, (bs == 1024u) ? 0u : 2u);   /* log(block_size / 1024) */
    wr32(sb + 0x1C, (bs == 1024u) ? 0u : 2u);
    wr32(sb + 0x20, pl->bpg);
    wr32(sb + 0x24, pl->bpg);
    wr32(sb + 0x28, pl->ipg);
    wr16(sb + 0x38, 0xEF53u);                   /* s_magic */
    wr16(sb + 0x3A, 1u);                        /* state: clean */
    wr16(sb + 0x3E, 0u);
    wr32(sb + 0x4C, pl->rev);
    wr32(sb + 0x54, SETUP_INO);
    /* Deliberately 256 for BOTH images: a rev 0 filesystem must ignore this
     * field (real rev 0 images store 0 here). */
    wr16(sb + 0x58, 256u);
    wr32(sb + 0x5C, 0);
    wr32(sb + 0x60, 0);
    wr32(sb + 0x64, 0);

    /* --- group descriptor 0 --- */
    gd = g_img + pl->gd_block * bs;
    wr32(gd + 0, 0);                            /* bg_block_bitmap */
    wr32(gd + 4, 0);                            /* bg_inode_bitmap */
    wr32(gd + 8, pl->itable_block);             /* bg_inode_table */
    wr16(gd + 0x0C, 0xFFFFu);
    wr16(gd + 0x0E, 0xFFFFu);
    wr16(gd + 0x10, 2u);

    /* --- inodes 2 (root), 3 (/bin), 4 (/bin/app) --- */
    {
        u32 blk[15];

        memset(blk, 0, sizeof(blk));
        blk[0] = pl->root_block;
        put_inode(2u, 0x41EDu, bs, 2u, blk);

        memset(blk, 0, sizeof(blk));
        blk[0] = pl->bin_block;
        put_inode(3u, 0x41EDu, bs, 2u, blk);

        memset(blk, 0, sizeof(blk));
        for (i = 0; i < 12u && i < pl->file_blocks; i++)
            blk[i] = pl->data_first + i;
        if (pl->file_blocks > 12u) blk[12] = pl->sgl_block;
        if (pl->dbl_block != 0) blk[13] = pl->dbl_block;
        put_inode(4u, 0x81A4u, pl->file_blocks * bs, 1u, blk);
    }

    /* --- indirect pointer blocks --- */
    if (pl->dbl_block != 0) {
        u8 *sgl = g_img + pl->sgl_block * bs;
        u8 *dbl = g_img + pl->dbl_block * bs;
        u8 *dbl2 = g_img + pl->dbl2_block * bs;
        for (i = 0; i < ptrs; i++)
            wr32(sgl + i * 4u, pl->data_first + 12u + i);
        wr32(dbl, pl->dbl2_block);
        for (i = 0; i < 4u; i++)
            wr32(dbl2 + i * 4u, pl->data_first + 12u + ptrs + i);
    } else {
        u8 *sgl = g_img + pl->sgl_block * bs;
        for (i = 0; i < pl->file_blocks - 12u; i++)
            wr32(sgl + i * 4u, pl->data_first + 12u + i);
    }

    /* --- file data --- */
    for (fb = 0; fb < pl->file_blocks; fb++) {
        u8 *d = g_img + (pl->data_first + fb) * bs;
        for (i = 0; i < bs; i++) d[i] = pattern_byte(fb, i);
    }

    /* --- directory blocks --- */
    dir_put(g_img + pl->root_block * bs, bs, root_names, root_inos,
            root_types, 3u);
    dir_put(g_img + pl->bin_block * bs, bs, bin_names, bin_inos, bin_types,
            3u);
}

/* ------------------------------------------------------------------ */
/* Memory block device                                                 */
/* ------------------------------------------------------------------ */

static u32 g_fail_lba = 0xFFFFFFFFu;

static int mem_read(u32 lba, u32 count, void *dst)
{
    u64 off = (u64)lba * 512u;
    u64 len = (u64)count * 512u;

    if (count == 0) return 1;
    if (off > g_img_len || len > (u64)g_img_len - off) return 1;
    memcpy(dst, g_img + off, (size_t)len);
    return 0;
}

static int late_fail_read(u32 lba, u32 count, void *dst)
{
    if (lba >= g_fail_lba) return 1;
    return mem_read(lba, count, dst);
}

static int always_fail_read(u32 lba, u32 count, void *dst)
{
    (void)lba;
    (void)count;
    (void)dst;
    return 1;
}

/* ------------------------------------------------------------------ */
/* Assertion helpers                                                   */
/* ------------------------------------------------------------------ */

static int verify_bytes(u64 offset, const u8 *buf, u32 n, u32 bs)
{
    u32 i;

    for (i = 0; i < n; i++) {
        u64 pos = offset + i;
        u32 fb = (u32)(pos / bs);
        u32 boff = (u32)(pos % bs);
        if (buf[i] != pattern_byte(fb, boff)) return 0;
    }
    return 1;
}

static void check_read(const char *tag, Ext2Fs *fs, u32 ino, u64 off, u32 len,
                       int want_rc)
{
    char name[160];
    int rc;

    memset(g_buf, 0xAA, sizeof(g_buf));
    rc = ext2_read_file(fs, ino, off, g_buf, len);
    snprintf(name, sizeof(name), "%s rc", tag);
    eqi(name, rc, want_rc);
    if (want_rc > 0) {
        snprintf(name, sizeof(name), "%s data", tag);
        ok(name, rc == want_rc && verify_bytes(off, g_buf, (u32)rc, fs->block_size));
    }
}

static void check_dirent(Ext2Fs *fs, u32 dir, u32 idx, int want_rc,
                         const char *want_name, u32 want_ino)
{
    char name[160];
    char nm[64];
    u32 ino = 0xDEADBEEFu;
    int rc;

    memset(nm, 0xAA, sizeof(nm));
    rc = ext2_readdir(fs, dir, idx, nm, sizeof(nm), &ino);
    snprintf(name, sizeof(name), "readdir(%u,%u) rc", (unsigned)dir,
             (unsigned)idx);
    eqi(name, rc, want_rc);
    if (want_rc != 0) return;
    snprintf(name, sizeof(name), "readdir(%u,%u) name", (unsigned)dir,
             (unsigned)idx);
    ok(name, strcmp(nm, want_name) == 0);
    snprintf(name, sizeof(name), "readdir(%u,%u) inode", (unsigned)dir,
             (unsigned)idx);
    eq64(name, ino, want_ino);
}

/* ------------------------------------------------------------------ */
/* 1 KiB blocks, rev 0, 128-byte inodes                                */
/* ------------------------------------------------------------------ */
static void test_bs1024(void)
{
    Ext2Fs fs;
    u32 ino = 0;
    u64 fsize;
    u32 file_bytes, i;
    char deep[512];

    printf("-- 1 KiB blocks / rev 0 / 128-byte inodes\n");
    build_image(1024u);
    ok("image fits in memory", g_img_len <= sizeof(g_img));
    eq64("image length", g_img_len, (u64)(g_plan.data_first + g_plan.file_blocks) * 1024u);

    memset(&fs, 0, sizeof(fs));
    eqi("mount", ext2_mount(&fs, mem_read), 0);
    eqi("block_size", (int)fs.block_size, 1024);
    eqi("inodes_count", (int)fs.inodes_count, 32);
    eqi("blocks_count", (int)fs.blocks_count, (int)g_plan.total_blocks);
    eqi("first_data_block", (int)fs.first_data_block, 1);
    eqi("blocks_per_group", (int)fs.blocks_per_group, 8192);
    eqi("inodes_per_group", (int)fs.inodes_per_group, 32);
    eqi("rev 0 inode_size (superblock field ignored)", (int)fs.inode_size, 128);
    eqi("ptrs_per_block", (int)fs.ptrs_per_block, 256);

    /* path lookup */
    eqi("lookup /", ext2_lookup(&fs, "/", &ino), 0);
    eq64("lookup / inode", ino, 2);
    eqi("lookup //", ext2_lookup(&fs, "//", &ino), 0);
    eq64("lookup // inode", ino, 2);
    eqi("lookup /bin", ext2_lookup(&fs, "/bin", &ino), 0);
    eq64("lookup /bin inode", ino, 3);
    eqi("lookup /bin/ (trailing slash)", ext2_lookup(&fs, "/bin/", &ino), 0);
    eq64("lookup /bin/ inode", ino, 3);
    eqi("lookup /bin/app", ext2_lookup(&fs, "/bin/app", &ino), 0);
    eq64("lookup /bin/app inode", ino, 4);
    eqi("lookup relative bin/app", ext2_lookup(&fs, "bin/app", &ino), 0);
    eq64("lookup relative bin/app inode", ino, 4);
    eqi("lookup /bin/./app", ext2_lookup(&fs, "/bin/./app", &ino), 0);
    eq64("lookup /bin/./app inode", ino, 4);
    eqi("lookup /bin/../bin/app", ext2_lookup(&fs, "/bin/../bin/app", &ino), 0);
    eq64("lookup /bin/../bin/app inode", ino, 4);
    eqi("lookup /bin/..", ext2_lookup(&fs, "/bin/..", &ino), 0);
    eq64("lookup /bin/.. inode", ino, 2);

    eqi("lookup missing /nope", ext2_lookup(&fs, "/nope", &ino), -1);
    eqi("lookup missing /bin/nope", ext2_lookup(&fs, "/bin/nope", &ino), -1);
    eqi("lookup /app (not in root)", ext2_lookup(&fs, "/app", &ino), -1);
    eqi("lookup below a file", ext2_lookup(&fs, "/bin/app/x", &ino), -1);
    eqi("lookup empty path", ext2_lookup(&fs, "", &ino), -1);
    eqi("lookup NULL path", ext2_lookup(&fs, NULL, &ino), -1);
    eqi("lookup NULL out", ext2_lookup(&fs, "/bin", NULL), -1);
    eqi("lookup NULL fs", ext2_lookup(NULL, "/bin", &ino), -1);

    /* overly deep path must be rejected, not recurse forever */
    deep[0] = '\0';
    for (i = 0; i < 80u; i++) strcat(deep, "/..");
    eqi("lookup 80-level path rejected", ext2_lookup(&fs, deep, &ino), -1);

    /* sizes */
    file_bytes = g_plan.file_blocks * 1024u;
    fsize = ext2_file_size(&fs, 4);
    eq64("file size", fsize, file_bytes);
    eq64("root dir size", ext2_file_size(&fs, 2), 1024);
    eq64("invalid inode size", ext2_file_size(&fs, 0), 0);
    eq64("out-of-range inode size", ext2_file_size(&fs, 9999), 0);

    /* full file: direct + single + double indirect */
    memset(g_buf, 0, sizeof(g_buf));
    eqi("read whole file rc", ext2_read_file(&fs, 4, 0, g_buf, file_bytes),
        (int)file_bytes);
    ok("read whole file content", verify_bytes(0, g_buf, file_bytes, 1024));

    /* partial and boundary-crossing reads */
    check_read("read block 0", &fs, 4, 0, 1024, 1024);
    check_read("read crosses block 0->1", &fs, 4, 500, 1000, 1000);
    check_read("read last byte of block 0", &fs, 4, 1023, 2, 2);
    check_read("read direct->single at 11/12", &fs, 4, 11u * 1024u + 900u,
               300, 300);
    check_read("read single-indirect start", &fs, 4, 12u * 1024u, 4096, 4096);
    check_read("read last single-indirect block", &fs, 4,
               267u * 1024u + 1000u, 100, 100);
    check_read("read single->double at 267/268", &fs, 4,
               267u * 1024u + 1000u, 1000, 1000);
    check_read("read double-indirect start", &fs, 4, 268u * 1024u, 4096, 4096);
    check_read("read cross double boundary", &fs, 4, 269u * 1024u + 1000u,
               2048, 2048);
    check_read("read tail clamps at EOF", &fs, 4, (u64)file_bytes - 900u,
               1024, 900);
    check_read("read last byte", &fs, 4, (u64)file_bytes - 1u, 10, 1);
    check_read("read exactly at EOF", &fs, 4, file_bytes, 10, 0);
    check_read("read past EOF", &fs, 4, (u64)file_bytes + 500u, 10, 0);
    check_read("read zero length", &fs, 4, 0, 0, 0);
    check_read("read len beyond EOF", &fs, 4, 0, file_bytes + 1000u, file_bytes);

    /* directories */
    check_dirent(&fs, 2, 0, 0, ".", 2);
    check_dirent(&fs, 2, 1, 0, "..", 2);
    check_dirent(&fs, 2, 2, 0, "bin", 3);
    check_dirent(&fs, 2, 3, -1, NULL, 0);
    check_dirent(&fs, 2, 0xFFFFFFFFu, -1, NULL, 0);
    check_dirent(&fs, 3, 0, 0, ".", 3);
    check_dirent(&fs, 3, 1, 0, "..", 2);
    check_dirent(&fs, 3, 2, 0, "app", 4);
    check_dirent(&fs, 3, 3, -1, NULL, 0);
    eqi("readdir on regular file", ext2_readdir(&fs, 4, 0, NULL, 0, &ino), -1);
    eqi("readdir on inode 0", ext2_readdir(&fs, 0, 0, NULL, 0, &ino), -1);
    eqi("readdir NULL fs", ext2_readdir(NULL, 2, 0, NULL, 0, &ino), -1);
    eqi("readdir NULL inode_out", ext2_readdir(&fs, 2, 0, NULL, 0, NULL), -1);

    /* name truncation */
    {
        char nm[8];
        u32 eino = 0;
        eqi("readdir name cap 2", ext2_readdir(&fs, 2, 2, nm, 2, &eino), 0);
        ok("readdir name cap 2 truncates to 'b'", strcmp(nm, "b") == 0);
        eq64("readdir name cap 2 inode", eino, 3);
        nm[0] = 'Z';
        eqi("readdir name cap 1", ext2_readdir(&fs, 2, 2, nm, 1, &eino), 0);
        ok("readdir name cap 1 writes empty string", nm[0] == '\0');
        eqi("readdir NULL name buffer", ext2_readdir(&fs, 2, 2, NULL, 0,
                                                    &eino), 0);
        eq64("readdir NULL name buffer inode", eino, 3);
        eqi("readdir burst (amortised)", ext2_readdir(&fs, 2, 2, nm, 8,
                                                     &eino), 0);
        ok("readdir exact name", strcmp(nm, "bin") == 0);
    }

    /* error paths: bad inode / not a regular file / bad dst */
    eqi("read dir as file", ext2_read_file(&fs, 2, 0, g_buf, 16), -1);
    eqi("read inode 0", ext2_read_file(&fs, 0, 0, g_buf, 16), -1);
    eqi("read out-of-range inode", ext2_read_file(&fs, 9999, 0, g_buf, 16), -1);
    eqi("read NULL dst", ext2_read_file(&fs, 4, 0, NULL, 16), -1);
    eqi("read NULL fs", ext2_read_file(NULL, 4, 0, g_buf, 16), -1);

    /* mid-file I/O error must fail cleanly (no crash, no bogus data) */
    {
        Ext2Fs fs2;
        u32 fail_lba = g_plan.data_first * 2u;   /* first file data LBA */
        g_fail_lba = fail_lba;
        eqi("mount with late-fail callback", ext2_mount(&fs2, late_fail_read), 0);
        eqi("read with I/O error", ext2_read_file(&fs2, 4, 0, g_buf, 1024), -1);
        g_fail_lba = 0xFFFFFFFFu;
    }

    /* corrupted directory entries terminate instead of looping */
    {
        u8 *root = g_img + g_plan.root_block * 1024u;
        u8 saved = (u8)root[4];   /* rec_len low byte of entry 0 */
        root[4] = 0;
        eqi("readdir rec_len 0 does not loop", ext2_readdir(&fs, 2, 0, NULL, 0,
                                                           &ino), -1);
        root[4] = (u8)0xFF;       /* rec_len 0x??FF > block */
        root[5] = 0xFF;
        eqi("readdir oversized rec_len", ext2_readdir(&fs, 2, 0, NULL, 0,
                                                     &ino), -1);
        root[4] = saved;
        root[5] = 0;
        root[6] = 200;            /* name_len beyond rec_len */
        eqi("readdir bogus name_len", ext2_readdir(&fs, 2, 0, NULL, 0,
                                                  &ino), -1);
        root[6] = (u8)strlen(".");
    }
}

/* ------------------------------------------------------------------ */
/* 4 KiB blocks, rev 1, 256-byte inodes                                */
/* ------------------------------------------------------------------ */
static void test_bs4096(void)
{
    Ext2Fs fs;
    u32 ino = 0;
    u32 file_bytes;

    printf("-- 4 KiB blocks / rev 1 / 256-byte inodes\n");
    build_image(4096u);
    ok("image fits in memory", g_img_len <= sizeof(g_img));

    memset(&fs, 0, sizeof(fs));
    eqi("mount", ext2_mount(&fs, mem_read), 0);
    eqi("block_size", (int)fs.block_size, 4096);
    eqi("inodes_count", (int)fs.inodes_count, 16);
    eqi("blocks_count", (int)fs.blocks_count, (int)g_plan.total_blocks);
    eqi("first_data_block", (int)fs.first_data_block, 0);
    eqi("rev 1 inode_size", (int)fs.inode_size, 256);
    eqi("ptrs_per_block", (int)fs.ptrs_per_block, 1024);

    eqi("lookup /", ext2_lookup(&fs, "/", &ino), 0);
    eq64("lookup / inode", ino, 2);
    eqi("lookup /bin", ext2_lookup(&fs, "/bin", &ino), 0);
    eq64("lookup /bin inode", ino, 3);
    eqi("lookup /bin/app", ext2_lookup(&fs, "/bin/app", &ino), 0);
    eq64("lookup /bin/app inode", ino, 4);
    eqi("lookup missing", ext2_lookup(&fs, "/bin/missing", &ino), -1);

    file_bytes = g_plan.file_blocks * 4096u;
    eq64("file size", ext2_file_size(&fs, 4), file_bytes);

    memset(g_buf, 0, sizeof(g_buf));
    eqi("read whole file rc", ext2_read_file(&fs, 4, 0, g_buf, file_bytes),
        (int)file_bytes);
    ok("read whole file content", verify_bytes(0, g_buf, file_bytes, 4096));

    check_read("read crosses block 0->1", &fs, 4, 4000, 200, 200);
    check_read("read direct->single at 11/12", &fs, 4, 11u * 4096u + 4000u,
               500, 500);
    check_read("read single-indirect start", &fs, 4, 12u * 4096u, 8192, 8192);
    check_read("read tail clamps at EOF", &fs, 4, (u64)file_bytes - 500u,
               4096, 500);
    check_read("read at EOF", &fs, 4, file_bytes, 16, 0);

    check_dirent(&fs, 2, 0, 0, ".", 2);
    check_dirent(&fs, 2, 1, 0, "..", 2);
    check_dirent(&fs, 2, 2, 0, "bin", 3);
    check_dirent(&fs, 2, 3, -1, NULL, 0);
    check_dirent(&fs, 3, 2, 0, "app", 4);
    check_dirent(&fs, 3, 3, -1, NULL, 0);
}

/* ------------------------------------------------------------------ */
/* mount / argument / corruption errors                                */
/* ------------------------------------------------------------------ */
static void test_errors(void)
{
    Ext2Fs fs;
    Ext2Fs zero;
    u32 ino = 0;
    u32 saved_len;
    u8 *sb;

    printf("-- mount and argument errors\n");
    build_image(1024u);
    saved_len = g_img_len;
    sb = g_img + 1024u;

    eqi("mount NULL fs", ext2_mount(NULL, mem_read), -1);
    eqi("mount NULL callback", ext2_mount(&fs, NULL), -1);
    eqi("mount failing callback", ext2_mount(&fs, always_fail_read), -1);

    memset(&zero, 0, sizeof(zero));
    eqi("lookup on zeroed fs", ext2_lookup(&zero, "/", &ino), -1);
    eqi("read on zeroed fs", ext2_read_file(&zero, 2, 0, g_buf, 16), -1);
    eqi("readdir on zeroed fs", ext2_readdir(&zero, 2, 0, NULL, 0, &ino), -1);
    eq64("size on zeroed fs", ext2_file_size(&zero, 2), 0);

    /* bad magic */
    sb[0x38] = 0x00;
    eqi("mount bad magic", ext2_mount(&fs, mem_read), -1);
    sb[0x38] = 0x53;
    sb[0x39] = 0xEF;

    /* unsupported block sizes */
    wr32(sb + 0x18, 1);                      /* 2048 -> unsupported */
    eqi("mount 2 KiB blocks", ext2_mount(&fs, mem_read), -1);
    wr32(sb + 0x18, 7);                      /* 128 KiB -> nonsense */
    eqi("mount nonsense block log", ext2_mount(&fs, mem_read), -1);
    wr32(sb + 0x18, 0);

    /* inconsistent geometry */
    wr32(sb + 0x00, 0);
    eqi("mount zero inodes", ext2_mount(&fs, mem_read), -1);
    wr32(sb + 0x00, 32);
    wr32(sb + 0x04, 0);
    eqi("mount zero blocks", ext2_mount(&fs, mem_read), -1);
    wr32(sb + 0x04, g_plan.total_blocks);
    wr32(sb + 0x14, g_plan.total_blocks);
    eqi("mount first_data_block past end", ext2_mount(&fs, mem_read), -1);
    wr32(sb + 0x14, 1);
    wr32(sb + 0x20, 0);
    eqi("mount zero blocks_per_group", ext2_mount(&fs, mem_read), -1);
    wr32(sb + 0x20, 8192);
    wr32(sb + 0x28, 0);
    eqi("mount zero inodes_per_group", ext2_mount(&fs, mem_read), -1);
    wr32(sb + 0x28, 32);

    /* truncated image: superblock is fine, everything after it is missing */
    g_img_len = 2048u;
    eqi("mount truncated image succeeds", ext2_mount(&fs, mem_read), 0);
    eqi("lookup on truncated image", ext2_lookup(&fs, "/bin", &ino), -1);
    eqi("size on truncated image", ext2_read_file(&fs, 4, 0, g_buf, 16), -1);
    eqi("readdir on truncated image", ext2_readdir(&fs, 2, 0, NULL, 0, &ino),
        -1);
    g_img_len = saved_len;                   /* restore the 1 KiB image length */

    /* rev 1 inode size validation on the 4 KiB image */
    build_image(4096u);
    sb = g_img + 1024u;
    wr16(sb + 0x58, 64);
    eqi("mount inode_size below 128", ext2_mount(&fs, mem_read), -1);
    wr16(sb + 0x58, 8192);
    eqi("mount inode_size above block", ext2_mount(&fs, mem_read), -1);
    wr16(sb + 0x58, 384);
    eqi("mount non power-of-two inode_size", ext2_mount(&fs, mem_read), -1);
    wr16(sb + 0x58, 256);
    eqi("mount restored rev 1 image", ext2_mount(&fs, mem_read), 0);
}

/* ------------------------------------------------------------------ */
int main(void)
{
    printf("ext2 driver host tests\n");
    test_bs1024();
    test_bs4096();
    test_errors();

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
