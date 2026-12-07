/* Read-only FAT12 driver — just enough for one floppy-sized volume.
 *
 * Mounts the FAT12 image the build places at FAT_LBA and answers the VFS
 * (/fat): root-directory enumeration, 8.3 lookup, and cluster-chain file
 * reads. No writes, no subdirectories, no LFN (names are upper-case 8.3).
 */
#ifndef RUDYOS_FAT_H
#define RUDYOS_FAT_H

#include "rudyos.h"

int  fat_mount(void);
int  fat_ready(void);
int  fat_lookup(const char *name83, u32 *cluster_out, u32 *size_out);
int  fat_read(u32 cluster, u64 offset, void *dst, u32 len, u32 size);
int  fat_readdir(u32 index, char *name_out, u32 cap, u32 *size_out);

#endif
