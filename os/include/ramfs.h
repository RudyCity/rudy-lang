/* RudyOS in-memory filesystem (ramfs) — API contract.
 *
 * Implemented by kernel/ramfs.c. The filesystem is flat (absolute paths like
 * "/apps/hello"), read-only for files, with a small descriptor table used by
 * the syscall layer. No allocation: all storage is static.
 */
#ifndef RUDYOS_RAMFS_H
#define RUDYOS_RAMFS_H

#include "rudyos.h"

#define RAMFS_MAX_FILES 16
#define RAMFS_MAX_FDS   16
#define RAMFS_MAX_NAME  64

/* Initialise the filesystem (clears all files and descriptors). */
int ramfs_init(void);

/* Create a file from a memory blob (copied into the ramfs arena). */
int ramfs_add(const char *path, const void *data, u32 len);

/* Register a file that points at caller-owned, stable memory instead of
 * copying it into the arena (e.g. a loaded disk image). The buffer must stay
 * valid and unchanged for as long as the entry exists; the filesystem never
 * frees or writes it. Same lookup/open/read/size semantics as ramfs_add().
 * Rejects NULL data, len == 0, bad/duplicate paths and a full file table. */
int ramfs_add_external(const char *path, const void *data, u32 len);

/* Look up a path; returns 0 and pointers on success, -1 if missing. */
int ramfs_lookup(const char *path, const u8 **data, u32 *len);

/* Open a path for reading; returns fd >= 0, or -1. */
int ramfs_open(const char *path, int flags);

/* Read from an open fd; returns bytes read (0 at EOF), -1 on error. */
int ramfs_read(int fd, void *buf, u32 n);

/* Write to an open fd; read-only files return -1. */
int ramfs_write(int fd, const void *buf, u32 n);

int ramfs_close(int fd);
int ramfs_size(int fd);

/* Enumeration for the shell: index 0..ramfs_count()-1. */
int ramfs_count(void);
const char *ramfs_name(int idx);
const u8 *ramfs_data(int idx);
u32 ramfs_len(int idx);

#endif
