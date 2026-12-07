/* Read-only ext2 mounted as /ext2 — VFS-facing API (see ext2_vfs.c). */
#ifndef RUDYOS_EXT2_VFS_H
#define RUDYOS_EXT2_VFS_H

#include "rudyos.h"

int  ext2_vfs_mount(void);      /* mount the image's ext2 volume; 0 = ok */
int  ext2_vfs_ready(void);
int  ext2_vfs_lookup(const char *path, u32 *inode_out);
u64  ext2_vfs_size(u32 inode);
int  ext2_vfs_rewrite(const char *path, const void *data, u32 len);
int  ext2_vfs_read(u32 inode, u64 offset, void *dst, u32 len);
int  ext2_vfs_readdir(u32 dir_inode, u32 index, char *name, u32 cap,
                      u32 *inode_out);

#endif
