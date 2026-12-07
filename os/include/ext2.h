/* RudyOS read-only ext2 driver — public contract.
 *
 * Implemented by kernel/ext2.c. The driver is freestanding: it never
 * allocates, never writes to the disk and keeps all state inside the
 * caller-owned Ext2Fs structure plus one static block buffer (so a single
 * filesystem may be mounted at a time and calls must not nest).
 *
 * The block device is abstracted behind a 512-byte-LBA sector reader with
 * the same shape as kernel/ata.c's ata_read_sectors(lba, count, dst):
 * return 0 on success and non-zero on failure. ext2 block N lives at
 * LBA N * (block_size / 512).
 *
 * Usage from the kernel:
 *
 *     static Ext2Fs g_rootfs;
 *     static Ext2Fs *rootfs;
 *
 *     if (ext2_mount(&g_rootfs, ata_read_sectors) == 0) rootfs = &g_rootfs;
 *
 * ext2_lookup() then resolves paths such as "/bin/busybox" to inode
 * numbers, ext2_file_size() / ext2_read_file() consume regular files and
 * ext2_readdir() enumerates directories for `ls`.
 */
#ifndef RUDYOS_EXT2_H
#define RUDYOS_EXT2_H

#include "rudyos.h"

#define EXT2_SUPER_MAGIC 0xEF53u
#define EXT2_ROOT_INO    2u

typedef struct {
    /* ---- supplied by the caller (e.g. ata_read_sectors) ---- */
    int (*read_sectors)(u32 lba, u32 count, void *dst);
    int (*write_sectors)(u32 lba, u32 count, const void *src);

    /* ---- geometry filled in by ext2_mount() ---- */
    u32 block_size;
    u32 inodes_count;
    u32 blocks_count;
    u32 first_data_block;
    u32 blocks_per_group;
    u32 inodes_per_group;

    /* ---- internal cache; opaque to callers ---- */
    u32 inode_size;
    u32 inodes_per_block;
    u32 ptrs_per_block;
    u32 gd_block;
    u32 groups_count;
    u32 rev_level;
    u32 mounted;
} Ext2Fs;

/* Read the superblock at byte offset 1024, validate it and cache the
 * geometry. Returns 0 on success, -1 on any error (NULL arguments, short
 * read, bad magic, unsupported block size, inconsistent geometry). A failed
 * mount leaves the fs unusable, never half-mounted. */
int ext2_mount(Ext2Fs *fs, int (*read_sectors)(u32 lba, u32 count, void *dst));

/* Resolve an absolute path ("/", "/bin/busybox") to an inode number.
 * Leading slashes and "."/".." components are handled by the on-disk
 * directory entries; relative paths are resolved from the root as well.
 * Returns 0 on success, -1 if the path is missing or not a directory walk. */
int ext2_lookup(Ext2Fs *fs, const char *path, u32 *inode_out);

/* Read up to len bytes of a regular file starting at byte offset; short
 * reads happen at EOF. Returns the number of bytes stored in dst, 0 at/past
 * EOF, or -1 on error (bad inode, not a regular file, I/O error). Sparse
 * file regions read back as zeroes. */
int ext2_read_file(Ext2Fs *fs, u32 inode, u64 offset, void *dst, u32 len);

/* Overwrite the data of an existing regular file in place: the file's first
 * direct block is rewritten (len <= block_size) and the inode size is updated,
 * then both are flushed through write_sectors. No bitmap/allocation changes,
 * so this cannot corrupt the volume; it is the deliberate first write step.
 * Returns 0 on success, -1 otherwise. */
int ext2_write_file_inplace(Ext2Fs *fs, u32 inode, const void *data, u32 len);

/* Byte size of an inode's data. Returns 0 for an invalid inode or an empty
 * file; the return type is u64 because ext2 files can exceed 4 GiB. */
u64 ext2_file_size(Ext2Fs *fs, u32 inode);

/* Enumerate a directory by index (0 = first on-disk entry, normally ".").
 * On success returns 0, copies the entry name NUL-terminated into
 * name_out/name_cap (truncated to name_cap-1 bytes; name_out may be NULL
 * when name_cap is 0) and stores the inode number. Returns -1 when the
 * index is past the last entry or the inode is not a directory. */
int ext2_readdir(Ext2Fs *fs, u32 inode, u32 index, char *name_out,
                 u32 name_cap, u32 *inode_out);

#endif
