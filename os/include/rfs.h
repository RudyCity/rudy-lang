/* RudyOS RFS - a tiny writable filesystem on the reserved disk area.
 *
 * Layout inside [FS_RFS_LBA, FS_RFS_LBA + FS_RFS_SECTORS):
 *   sector 0        superblock (magic "RFS1", next data sector, entry count)
 *   sectors 1..4    directory table: 32 entries x 64 bytes
 *   sectors 5..2046 data area (512-byte sectors, append-only allocation)
 *   last sector     reserved for the boot-counter scratch proof
 *
 * Limits are deliberate: flat namespace (no subdirectories), one block size,
 * append-only allocation (unlink frees the directory slot but not the sectors),
 * max 32 entries. Enough to prove a writable filesystem through the VFS.
 */
#ifndef RUDYOS_RFS_H
#define RUDYOS_RFS_H

#include "rudyos.h"

#define RFS_MAGIC      0x31534652u   /* "RFS1" little-endian */
#define RFS_MAX_FILES  32
#define RFS_NAME_LEN   32
#define RFS_FIRST_DATA 5u

/* Mount (or format when the magic is absent) the RFS area. 0 on success. */
int rfs_mount(void);

/* Directory operations. 0 on success, negative errno-like value otherwise. */
int rfs_lookup(const char *name, u32 *idx);
int rfs_open(const char *name, int create, int truncate, u32 *idx);
int rfs_unlink(const char *name);
int rfs_readdir(u32 index, char *name, u32 cap, u32 *size);

/* File I/O; both return bytes transferred or a negative errno-like value. */
int rfs_read(u32 idx, u64 off, void *dst, u32 len);
int rfs_write(u32 idx, u64 off, const void *src, u32 len);
u64 rfs_size(u32 idx);

/* Wipe and re-create the filesystem (used by the boot self-test). */
int rfs_format(void);

#endif
