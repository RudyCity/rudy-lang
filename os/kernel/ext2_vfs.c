/* Read-only ext2 mount exposed to the VFS as /ext2.
 *
 * The driver in ext2.c intentionally keeps one static block buffer and a
 * caller-owned Ext2Fs; this thin layer owns the single mounted instance and
 * adapts the on-disk paths (relative to the ext2 root) to the VFS.
 */
#include "rudyos.h"
#include "ext2.h"
#include "ext2_vfs.h"
#include "fs_image.h"

static Ext2Fs g_ext2;
static int g_ext2_ready;

static int ext2_read_lba(u32 lba, u32 count, void *dst)
{
    return ata_read_sectors(FS_IMAGE_LBA + lba, count, dst);
}

static int ext2_write_lba(u32 lba, u32 count, const void *src)
{
    return ata_write_sectors(FS_IMAGE_LBA + lba, count, src);
}

int ext2_vfs_mount(void)
{
    if (FS_IMAGE_LBA == 0) return -1;
    if (g_ext2_ready) return 0;
    if (ext2_mount(&g_ext2, ext2_read_lba) != 0) return -1;
    g_ext2.write_sectors = ext2_write_lba;
    g_ext2_ready = 1;
    return 0;
}

int ext2_vfs_ready(void)
{
    return g_ext2_ready;
}

int ext2_vfs_lookup(const char *path, u32 *inode_out)
{
    if (!g_ext2_ready) return -1;
    return ext2_lookup(&g_ext2, path, inode_out);
}

u64 ext2_vfs_size(u32 inode)
{
    if (!g_ext2_ready) return 0;
    return ext2_file_size(&g_ext2, inode);
}

int ext2_vfs_read(u32 inode, u64 offset, void *dst, u32 len)
{
    if (!g_ext2_ready) return -1;
    return ext2_read_file(&g_ext2, inode, offset, dst, len);
}

int ext2_vfs_rewrite(const char *path, const void *data, u32 len)
{
    u32 ino;
    if (!g_ext2_ready || path == NULL) return -1;
    if (ext2_lookup(&g_ext2, path, &ino) != 0) return -1;
    return ext2_write_file_inplace(&g_ext2, ino, data, len);
}

int ext2_vfs_readdir(u32 dir_inode, u32 index, char *name, u32 cap,
                     u32 *inode_out)
{
    if (!g_ext2_ready) return -1;
    return ext2_readdir(&g_ext2, dir_inode, index, name, cap, inode_out);
}
