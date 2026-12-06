/* RudyOS in-memory filesystem (ramfs).
 *
 * Static storage only: a 512 KiB content arena, a fixed file table and a fixed
 * descriptor table. Files are created from memory blobs (copied into the
 * arena) or registered over caller-owned memory (no copy, for loaded images),
 * paths are flat absolute strings, and every file is read-only. Nothing here
 * allocates and nothing here calls kprintf.
 */
#include "ramfs.h"

/* Copied file contents live here. 512 KiB is the contract minimum. */
#define RAMFS_ARENA_SIZE (512u * 1024u)

typedef struct {
    char name[RAMFS_MAX_NAME];
    u32  offset;              /* start inside g_arena (copied files) */
    const u8 *ext;            /* caller-owned memory (external files) */
    u32  len;
    int  used;
    int  external;            /* 1 = data lives in ext, not in g_arena */
} RamfsFile;

typedef struct {
    int  used;
    int  file;                /* index into g_files */
    u32  offset;              /* per-descriptor read cursor */
} RamfsFd;

static RamfsFile g_files[RAMFS_MAX_FILES];
static RamfsFd   g_fds[RAMFS_MAX_FDS];
/* The arena is 512 KiB of static scratch. kernel/linker.ld places this
 * section at 1 MiB (NOLOAD, above the 0x90000 boot stack and the VGA hole)
 * so it stays out of the flat kernel binary and out of .bss. */
static u8        g_arena[RAMFS_ARENA_SIZE]
    __attribute__((section(".ramfs_arena"), aligned(16)));
static u32       g_arena_used;
static int       g_file_count;

/* A path is valid when it is non-empty, absolute, and fits the name buffer
 * including the terminating NUL (RAMFS_MAX_NAME bytes total => < 64 chars). */
static int path_ok(const char *path)
{
    usize n;

    if (!path || path[0] != '/') return 0;
    n = strlen(path);
    return n < RAMFS_MAX_NAME;
}

/* Content of a file, wherever it lives. */
static const u8 *file_data(const RamfsFile *f)
{
    return f->external ? f->ext : g_arena + f->offset;
}

/* Index of an existing file, or -1. */
static int find_file(const char *path)
{
    int i;

    if (!path_ok(path)) return -1;
    for (i = 0; i < g_file_count; i++) {
        if (strcmp(g_files[i].name, path) == 0) return i;
    }
    return -1;
}

int ramfs_init(void)
{
    memset(g_files, 0, sizeof(g_files));
    memset(g_fds, 0, sizeof(g_fds));
    g_arena_used = 0;
    g_file_count = 0;
    return 0;
}

int ramfs_add(const char *path, const void *data, u32 len)
{
    RamfsFile *f;
    usize n;

    if (!path_ok(path)) return -1;
    if (len != 0 && !data) return -1;
    if (g_file_count >= RAMFS_MAX_FILES) return -1;
    if (find_file(path) >= 0) return -1;
    /* Reject before touching any state so a failed add is a no-op. */
    if (len > RAMFS_ARENA_SIZE - g_arena_used) return -1;

    f = &g_files[g_file_count];
    n = strlen(path);
    memcpy(f->name, path, n + 1);
    if (len) memcpy(g_arena + g_arena_used, data, len);
    f->offset = g_arena_used;
    f->ext = NULL;
    f->len = len;
    f->used = 1;
    f->external = 0;

    g_arena_used += len;
    g_file_count++;
    return 0;
}

int ramfs_add_external(const char *path, const void *data, u32 len)
{
    RamfsFile *f;

    if (!path_ok(path)) return -1;
    if (!data || len == 0) return -1;
    if (g_file_count >= RAMFS_MAX_FILES) return -1;
    if (find_file(path) >= 0) return -1;

    f = &g_files[g_file_count];
    memcpy(f->name, path, strlen(path) + 1);
    f->offset = 0;
    f->ext = (const u8 *)data;   /* no copy: the caller keeps ownership */
    f->len = len;
    f->used = 1;
    f->external = 1;

    g_file_count++;
    return 0;
}

int ramfs_lookup(const char *path, const u8 **data, u32 *len)
{
    int i = find_file(path);

    if (i < 0) return -1;
    if (data) *data = file_data(&g_files[i]);
    if (len) *len = g_files[i].len;
    return 0;
}

int ramfs_open(const char *path, int flags)
{
    int i, fd;

    (void)flags;              /* every file is read-only; flags are accepted */
    i = find_file(path);
    if (i < 0) return -1;

    for (fd = 0; fd < RAMFS_MAX_FDS; fd++) {
        if (g_fds[fd].used) continue;
        g_fds[fd].used = 1;
        g_fds[fd].file = i;
        g_fds[fd].offset = 0;
        return fd;
    }
    return -1;
}

int ramfs_read(int fd, void *buf, u32 n)
{
    RamfsFd *h;
    const RamfsFile *f;
    u32 left, take;

    if (fd < 0 || fd >= RAMFS_MAX_FDS) return -1;
    h = &g_fds[fd];
    if (!h->used) return -1;
    if (n == 0) return 0;
    if (!buf) return -1;

    f = &g_files[h->file];
    left = f->len - h->offset;
    if (left == 0) return 0;
    take = (n < left) ? n : left;
    memcpy(buf, file_data(f) + h->offset, take);
    h->offset += take;
    return (int)take;
}

int ramfs_write(int fd, const void *buf, u32 n)
{
    (void)fd;
    (void)buf;
    (void)n;
    return -1;                /* read-only filesystem */
}

int ramfs_close(int fd)
{
    if (fd < 0 || fd >= RAMFS_MAX_FDS) return -1;
    if (!g_fds[fd].used) return -1;
    g_fds[fd].used = 0;
    g_fds[fd].file = -1;
    g_fds[fd].offset = 0;
    return 0;
}

int ramfs_size(int fd)
{
    if (fd < 0 || fd >= RAMFS_MAX_FDS) return -1;
    if (!g_fds[fd].used) return -1;
    return (int)g_files[g_fds[fd].file].len;
}

int ramfs_count(void)
{
    return g_file_count;
}

const char *ramfs_name(int idx)
{
    if (idx < 0 || idx >= g_file_count) return NULL;
    return g_files[idx].name;
}

const u8 *ramfs_data(int idx)
{
    if (idx < 0 || idx >= g_file_count) return NULL;
    return file_data(&g_files[idx]);
}

u32 ramfs_len(int idx)
{
    if (idx < 0 || idx >= g_file_count) return 0;
    return g_files[idx].len;
}
