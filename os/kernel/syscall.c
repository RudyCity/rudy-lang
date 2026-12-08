/* Linux-style int 0x80 / SYSCALL dispatch for ring-3 programs.
 *
 * x86-64 Linux syscall ABI: rax = number, rdi/rsi/rdx/r10/r8/r9 = arguments,
 * result in rax (a negative errno on failure). Both the legacy int 0x80 gate
 * (kernel/idt.c -> isr128 -> syscall_dispatch) and the native SYSCALL path
 * (kernel/syscall_entry.S) hand the same `struct Regs` to syscall_dispatch().
 *
 * Numbers follow arch/x86/entry/syscalls/syscall_64.tbl; only the subset a
 * static musl binary (Alpine busybox 1.36.1) needs to reach main() is
 * implemented. The kernel identity-maps physical RAM, so every user pointer is
 * validated before it is dereferenced and no code path panics on bad input.
 *
 * Memory windows handed to ring 3 (all mapped by user_map()):
 *   0x00400000 .. 0x08000000  ELF image (elf.c) + user stack at 0x07F00000
 *   0x01000000 .. 0x02000000  brk heap
 *   0x02000000 .. 0x04000000  anonymous mmap window
 * Everything stays below USER_IMAGE_LIMIT (0x08000000), far below the 256 MiB
 * of RAM QEMU provides, so no kernel fault can be caused by a user address.
 */
#include "rudyos.h"
#include "paging.h"

/* /proc virtual-file helpers (defined below, used by read/lseek/stat). */
static int proc_lookup(const char *name);
static int is_digits(const char *s)
{
    if (*s == 0) return 0;
    while (*s) { if (*s < '0' || *s > '9') return 0; s++; }
    return 1;
}

static int parse_pid(const char *s)
{
    int v = 0;
    while (*s >= '0' && *s <= '9') v = v * 10 + (*s++ - '0');
    return v;
}

static int proc_render(int idx, char *buf, u32 cap);
#include "ramfs.h"
#include "task.h"
#include "proc.h"
#include "pipe.h"
#include "rfs.h"
#include "ext2_vfs.h"
#include "fat.h"
#include "signal.h"

extern u64 g_user_kernel_rsp;
extern u64 g_user_kernel_rip;
extern volatile u64 g_user_exit_code;

static u64 g_syscalls = 0;
static Regs *g_current_regs;

/* fork(): copy the parent's user callee-saved registers for the child entry. */
void syscall_fork_regs(u64 out[6])
{
    if (g_current_regs == NULL) {
        int i;
        for (i = 0; i < 6; i++) out[i] = 0;
        return;
    }
    out[0] = g_current_regs->rbx;
    out[1] = g_current_regs->rbp;
    out[2] = g_current_regs->r12;
    out[3] = g_current_regs->r13;
    out[4] = g_current_regs->r14;
    out[5] = g_current_regs->r15;
}
static int path_from_user(u64 ptr, char *out, u64 outsz);
static const char *task_cwd(void);
static int resolve_path(const char *in, char *out, u32 cap);
static int fd_link_target(Fd *f, char *buf, u32 cap);
static u64 stat_path_kernel(const char *path, u64 st_ptr);
static int applet_alias_path(const char *path);
static int dir_kind_of(const char *path);
static u64 dir_open(const char *path);

/* Saved by syscall_entry.S on SYSCALL (user stack pointer). */
u64 g_user_entry_rsp;

u64 syscall_count(void) { return g_syscalls; }

/* ------------------------------------------------- x86-64 syscall numbers */

#define SYS_DUP             32
#define SYS_DUP2            33
#define SYS_PIPE            22
#define SYS_CLONE           56
#define SYS_FORK            57
#define SYS_VFORK           58
#define SYS_EXECVE          59
#define SYS_WAIT4           61
#define SYS_PIPE2           293
#define SYS_SENDTO          44
#define SYS_RECVFROM        45
#define SYS_FUTEX           202
#define SYS_SOCKET          41
#define SYS_CONNECT         42
#define SYS_ACCEPT          43
#define SYS_BIND            49
#define SYS_LISTEN          50
#define SYS_GETSOCKNAME     51
#define SYS_GETPEERNAME     52
#define SYS_UNLINK          87
#define SYS_UNLINKAT        263
#define SYS_SHUTDOWN        48
#define SYS_SOCKETPAIR      53
#define SYS_FSTAT           5
#define SYS_LSEEK           8
#define SYS_MPROTECT        10
#define SYS_MUNMAP          11
#define SYS_RT_SIGACTION    13
#define SYS_RT_SIGPROCMASK  14
#define SYS_RT_SIGRETURN    15
#define SYS_IOCTL           16
#define SYS_READV           19
#define SYS_WRITEV          20
#define SYS_SCHED_YIELD     24
#define SYS_NANOSLEEP       35
#define SYS_KILL            62
#define SYS_TGKILL          234
#define SYS_UNAME           63
#define SYS_GETCWD          79
#define SYS_CHDIR           80
#define SYS_ACCESS          21
#define SYS_GETGROUPS       115
#define PPID_FD_MAGIC       0x4000
#define PPID_FDINFO_MAGIC   0x2000
#define SYS_UTIMENSAT       280
#define SYS_STATFS          137
#define SYS_FSTATFS         138
#define SYS_FACCESSAT       269
#define SYS_RENAME          82
#define SYS_RENAMEAT        264
#define SYS_CHMOD           90
#define SYS_CHOWN           92
#define SYS_FCHOWN          93
#define SYS_LCHOWN          94
#define SYS_FCHOWNAT        260
#define SYS_FCHMOD          91
#define SYS_FCHMODAT        268
#define SYS_GETTIMEOFDAY    96
#define SYS_GETRLIMIT       97
#define SYS_GETUID          102
#define SYS_GETGID          104
#define SYS_SETUID          105
#define SYS_SETGID          106
#define SYS_GETEUID         107
#define SYS_GETEGID         108
#define SYS_GETPPID         110
#define SYS_SETREUID        113
#define SYS_SETREGID        114
#define SYS_SETGROUPS       116
#define SYS_SETRESUID       117
#define SYS_SETRESGID       119
#define SYS_SIGALTSTACK     131
#define SYS_ARCH_PRCTL      158
#define SYS_GETTID          186
#define SYS_SET_TID_ADDRESS 218
#define SYS_CLOCK_GETTIME   228
#define SYS_EXIT_GROUP      231
#define SYS_OPENAT          257
#define SYS_NEWFSTATAT      262
#define SYS_SET_ROBUST_LIST 273
#define SYS_PRLIMIT64       302
#define SYS_GETRANDOM       318
#define SYS_STAT            4
#define SYS_LSTAT           6
#define SYS_FCNTL           72
#define SYS_GETDENTS64      217
#define SYS_READLINK        89
#define SYS_READLINKAT      267
#define SYS_POLL            7
#define SYS_SELECT          23
#define SYS_GETCWD          79
#define SYS_RSEQ            334

/* errno values (asm-generic/errno-base.h) and negative-result helper. */
#define EPERM_   1
#define ENOENT_  2
#define EIO_     5
#define EBADF_   9
#define ENOMEM_  12
#define EFAULT_  14
#define EINVAL_  22
#define EROFS_   30
#define ENOTTY_  25
#define ESPIPE_  29
#define ERANGE_  34
#define ENOSYS_  38
#define ECHILD_  10
#define EAGAIN_  11
#define ETIMEDOUT_ 110
#define ENOTCONN_  107
#define EMFILE_  24
#define EPIPE_   32

#define ERR(e) ((u64)(i64)(-(i64)(e)))

/* ------------------------------------------------------------ user memory */

/* Hard upper bound for any user pointer the kernel dereferences.
 *
 * USER_LIMIT is 0x80000000 (2 GiB), but the identity map only has real RAM in
 * the first 256 MiB; touching an address above that from ring 0 would fault
 * the kernel. Every user region we create (image, stack, brk heap, mmap
 * window) lives below USER_IMAGE_LIMIT (0x08000000), so use that as the cap. */
#define USER_SAFE_LIMIT 0x40000000ULL   /* user windows must stay under 1 GiB */

static int user_range_ok(u64 addr, u64 len)
{
    if (addr < USER_BASE) return 0;
    if (addr + len < addr) return 0;
    if (addr + len > USER_SAFE_LIMIT) return 0;
    return 1;
}

static int copy_from_user(void *dst, u64 src, u64 len)
{
    if (len == 0) return 0;
    if (!user_range_ok(src, len)) return -1;
    memcpy(dst, (const void *)(usize)src, (usize)len);
    return 0;
}

static int copy_to_user(u64 dst, const void *src, u64 len)
{
    if (len == 0) return 0;
    if (!user_range_ok(dst, len)) return -1;
    memcpy((void *)(usize)dst, src, (usize)len);
    return 0;
}

static int user_write_u64(u64 dst, u64 val)
{
    return copy_to_user(dst, &val, sizeof(val));
}

static const u8 g_zeros[64];

static int user_zero(u64 dst, u64 len)
{
    while (len != 0) {
        u64 n = (len > sizeof(g_zeros)) ? (u64)sizeof(g_zeros) : len;
        if (copy_to_user(dst, g_zeros, n) != 0) return -1;
        dst += n;
        len -= n;
    }
    return 0;
}

/* ------------------------------------------------------------- CPU helpers */

static inline u64 rdmsr_u64(u32 msr)
{
    u32 lo, hi;
    __asm__ volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(msr));
    return ((u64)hi << 32) | lo;
}

static inline void wrmsr_u64(u32 msr, u64 val)
{
    __asm__ volatile("wrmsr" :: "c"(msr), "a"((u32)val), "d"((u32)(val >> 32)));
}

/* --------------------------------------------------------- file descriptors
 *
 * v0.4: every process owns a 16-entry descriptor table (Task.fds). Slot index
 * IS the user fd number, so dup2() is a table copy and fork() inherits the
 * table. Kinds: stdio (0/1/2), ramfs file (path remembered at open time so
 * seek is exact), pipe read/write end. Pipes can block the calling task.
 */
static Fd *cur_fd(u64 fd)
{
    Task *t = task_current();
    if (t == NULL || fd >= TASK_MAX_FDS) return NULL;
    if (t->fds[fd].kind == FD_FREE) return NULL;
    return &t->fds[fd];
}

/* Lowest free fd >= `from`, or -1. */
static int fd_slot_alloc(int from)
{
    Task *t = task_current();
    int i;
    if (t == NULL) return -1;
    for (i = from; i < TASK_MAX_FDS; i++) {
        if (t->fds[i].kind == FD_FREE) return i;
    }
    return -1;
}

static void fd_release(int fd)
{
    Task *t = task_current();
    if (t == NULL || fd < 0 || fd >= TASK_MAX_FDS) return;
    t->fds[fd].kind = FD_FREE;
    t->fds[fd].idx = -1;
    t->fds[fd].pos = 0;
    t->fds[fd].path[0] = 0;
}

static void fd_set_stdio(int fd)
{
    Task *t = task_current();
    if (t == NULL || fd < 0 || fd >= TASK_MAX_FDS) return;
    t->fds[fd].kind = FD_STDIO;
    t->fds[fd].idx = -1;
    t->fds[fd].pos = 0;
    t->fds[fd].path[0] = 0;
}

/* -------------------------------------------------------------- sys_write */

static u64 sys_write(u64 fd, u64 buf, u64 count)
{
    char tmp[513];
    Fd *f;

    if (count == 0) return 0;
    if (count > 0x100000ULL) return (u64)-22;  /* absurd length: refuse */
    f = cur_fd(fd);
    if ((fd == 1 || fd == 2) && (f == NULL || f->kind == FD_STDIO)) {
        if (count > sizeof(tmp) - 1) count = sizeof(tmp) - 1;
        if (copy_from_user(tmp, buf, count) != 0) return ERR(EFAULT_);
        tmp[count] = 0;
        kprintf("%s", tmp);
        return count;
    }
    if (f == NULL) return ERR(EBADF_);
    if (f->kind == FD_RAMFS) {
        if (count > 512) count = 512;
        if (copy_from_user(tmp, buf, count) != 0) return ERR(EFAULT_);
        return (u64)(i64)ramfs_write(f->idx, tmp, (u32)count);
    }
    if (f->kind == FD_TIMER) {
        return ERR(EINVAL_);             /* use timerfd_settime */
    }
    if (f->kind == FD_SIGFD) {
        return ERR(EINVAL_);
    }
    if (f->kind == FD_EVENT) {
        u64 v = 0;
        if (count != 8) return ERR(EINVAL_);
        if (copy_from_user(&v, buf, 8) != 0) return ERR(EFAULT_);
        if (v == 0xFFFFFFFFFFFFFFFFULL) return ERR(EINVAL_);
        f->pos += v;
        return 8;
    }
    if (f->kind == FD_DEV) {
        if (f->idx == 2) {               /* /dev/tty: echo to console */
            if (count > sizeof(tmp) - 1) count = sizeof(tmp) - 1;
            if (copy_from_user(tmp, buf, count) != 0) return ERR(EFAULT_);
            tmp[count] = 0;
            kprintf("%s", tmp);
        }
        return count;                    /* null/zero discard */
    }
    if (f->kind == FD_FAT || f->kind == FD_EXT2) return ERR(EROFS_);
    if (f->kind == FD_RFS) {
        int n;
        if (!user_range_ok(buf, count)) return ERR(EFAULT_);
        n = rfs_write((u32)f->idx, f->pos, (const void *)(usize)buf, (u32)count);
        if (n < 0) return ERR(-n);
        f->pos += (u64)n;
        return (u64)n;
    }
    if (f->kind == FD_PIPE_W) {
        u64 done = 0;
        while (done < count) {
            u64 chunk = count - done;
            int n;
            if (chunk > 512) chunk = 512;
            if (copy_from_user(tmp, buf + done, chunk) != 0) {
                return done > 0 ? done : ERR(EFAULT_);
            }
            n = pipe_write_fd(f->idx, tmp, (u32)chunk);
            if (n < 0) return done > 0 ? done : ERR(-n);
            done += (u64)n;
        }
        return done;
    }
    return ERR(EBADF_);
}

/* --------------------------------------------------------------- sys_read */

static const u8 g_zero_page[4096];

static u64 sys_read(u64 fd, u64 buf, u64 count)
{
    char tmp[512];
    Fd *f;

    if (count == 0) return 0;
    if (count > 0x100000ULL) return (u64)-22;  /* absurd length: refuse */
    f = cur_fd(fd);
    if (fd == 0 && (f == NULL || f->kind == FD_STDIO)) return 0;  /* no keyboard input yet */
    if (f == NULL) return ERR(EBADF_);
    if (f->kind == FD_SIGFD) {
        Task *pt = task_current();
        u64 pend;
        if (count < 8) return ERR(EINVAL_);
        if (pt == NULL) return ERR(EINVAL_);
        pend = pt->sig.pending & f->size;
        if (pend == 0) return ERR(EAGAIN_);
        if (copy_to_user(buf, &pend, 8) != 0) return ERR(EFAULT_);
        pt->sig.pending &= ~pend;
        return 8;
    }
    if (f->kind == FD_TIMER) {
        u64 now = timer_ms(), n = 1;
        if (!f->idx || now < f->pos) return ERR(EAGAIN_);
        if (f->size != 0) {
            n = 1 + (now - f->pos) / f->size;
            f->pos += n * f->size;
        } else {
            f->idx = 0;                  /* one-shot disarms */
        }
        if (count < 8) return ERR(EINVAL_);
        if (copy_to_user(buf, &n, 8) != 0) return ERR(EFAULT_);
        return 8;
    }
    if (f->kind == FD_EVENT) {
        u64 v;
        if (count < 8) return ERR(EINVAL_);
        if (f->pos == 0) return ERR(EAGAIN_);
        v = f->pos;
        f->pos = 0;
        if (copy_to_user(buf, &v, 8) != 0) return ERR(EFAULT_);
        return 8;
    }
    if (f->kind == FD_DEV) {
        if (f->idx == 3) {               /* /dev/random|urandom: xorshift */
            u64 n = count > 256 ? 256 : count;
            static u32 rng = 0x12345678u;
            u32 r = rng;
            u8 rb[256];
            u64 i;
            if (!user_range_ok(buf, n)) return ERR(EFAULT_);
            for (i = 0; i < n; i++) {
                r ^= r << 13; r ^= r >> 17; r ^= r << 5;
                rb[i] = (u8)(r >> 16);
            }
            rng = r;
            if (copy_to_user(buf, rb, n) != 0) return ERR(EFAULT_);
            return n;
        }
        if (f->idx == 1) {               /* /dev/zero */
            u64 n = count > 4096 ? 4096 : count;
            if (!user_range_ok(buf, n)) return ERR(EFAULT_);
            if (copy_to_user(buf, (const void *)g_zero_page, n) != 0)
                return ERR(EFAULT_);
            return n;
        }
        return 0;                        /* null/tty: EOF */
    }
    if (f->kind == FD_RAMFS) {
        const u8 *data = NULL;
        u32 len = 0;
        u64 take;
        if (ramfs_lookup(f->path, &data, &len) != 0 || !data) return ERR(EBADF_);
        if (f->pos >= (u64)len) return 0;
        take = (u64)len - f->pos;
        if (take > count) take = count;
        if (copy_to_user(buf, data + (usize)f->pos, take) != 0) return ERR(EFAULT_);
        f->pos += take;
        return take;
    }
    if (f->kind == FD_FAT) {
        int n;
        if (!user_range_ok(buf, count)) return ERR(EFAULT_);
        n = fat_read((u32)f->idx, f->pos, (void *)(usize)buf, (u32)count,
                     (u32)f->size);
        if (n < 0) return ERR(EIO_);
        f->pos += (u64)n;
        return (u64)n;
    }
    if (f->kind == FD_EXT2) {
        int n;
        if (!user_range_ok(buf, count)) return ERR(EFAULT_);
        n = ext2_vfs_read((u32)f->idx, f->pos, (void *)(usize)buf, (u32)count);
        if (n < 0) return ERR(EIO_);
        f->pos += (u64)n;
        return (u64)n;
    }
    if (f->kind == FD_RFS) {
        int n;
        if (!user_range_ok(buf, count)) return ERR(EFAULT_);
        n = rfs_read((u32)f->idx, f->pos, (void *)(usize)buf, (u32)count);
        if (n < 0) return ERR(-n);
        f->pos += (u64)n;
        return (u64)n;
    }
    if (f->kind == FD_PROC) {
        char pbuf[512];
        int n = proc_render((int)f->idx, pbuf, sizeof(pbuf));
        u64 take;
        if (f->pos >= (u64)n) return 0;
        take = (u64)n - f->pos;
        if (take > count) take = count;
        if (copy_to_user(buf, pbuf + (usize)f->pos, take) != 0)
            return ERR(EFAULT_);
        f->pos += take;
        return take;
    }
    if (f->kind == FD_SOCK) {
        int n;
        if (count > sizeof(tmp)) count = sizeof(tmp);
        n = pipe_read_fd((int)f->idx, tmp, (u32)count);
        if (n < 0) return ERR(-n);
        if (n == 0) return 0;
        if (copy_to_user(buf, tmp, (u64)n) != 0) return ERR(EFAULT_);
        return (u64)n;
    }
    if (f->kind == FD_PIPE_R) {
        int n;
        if (count > sizeof(tmp)) count = sizeof(tmp);
        n = pipe_read_fd(f->idx, tmp, (u32)count);
        if (n < 0) return ERR(-n);
        if (n == 0) return 0;                       /* EOF */
        if (copy_to_user(buf, tmp, (u64)n) != 0) return ERR(EFAULT_);
        return (u64)n;
    }
    return ERR(EBADF_);
}

/* ------------------------------------------- /proc virtual files (v0.5 S4) */

static const char *const g_proc_names[] = {
    "cpuinfo", "meminfo", "version", "uptime", "self/status", "self/stat",
    "self/maps", "self/cmdline", "mounts", "self/fd",
    "loadavg", "stat"
};

static int proc_lookup(const char *name)
{
    u32 i;
    for (i = 0; i < sizeof(g_proc_names) / sizeof(g_proc_names[0]); i++) {
        if (strcmp(name, g_proc_names[i]) == 0) return (int)i;
    }
    return -1;
}

static int proc_render(int idx, char *buf, u32 cap)
{
    int n = 0;
    Task *t = task_current();

    if (idx & PPID_FDINFO_MAGIC) {
        u32 pid = (u32)(idx >> 5) & 0xFF;
        u32 fd = (u32)idx & 0x1F;
        Task *pt = task_get((int)pid);
        if (pt == NULL || fd >= TASK_MAX_FDS || pt->fds[fd].kind == FD_FREE)
            return 0;
        return ksnprintf(buf, cap, "pos:\t%lu\nflags:\t0%o\nmnt_id:\t0\n",
                         (unsigned long)pt->fds[fd].pos,
                         pt->fds[fd].kind == FD_PIPE_R ? 0 : 1);
    }
    if (idx & PPID_FD_MAGIC) {
        u32 pid = (u32)(idx >> 3) & 0x7FF;
        u32 file = (u32)idx & 7;
        Task *pt = task_get((int)pid);
        if (pt == NULL) return 0;
        switch (file) {
        case 0:  /* status */
            return ksnprintf(buf, cap,
                "Name:\t%s\nState:\tR (running)\nPid:\t%d\nPPid:\t%d\n"
                "Uid:\t0\t0\t0\t0\nGid:\t0\t0\t0\t0\n",
                pt->name, pt->pid, pt->ppid);
        case 1:  /* stat: pid (comm) state ppid pgrp session tty tpgid flags
                   minflt cminflt majflt cmajflt utime stime cutime cstime
                   priority nice threads itreal starttime vsize rss */
            return ksnprintf(buf, cap,
                "%d (%s) R %d %d %d 0 0 0 0 0 0 0 0 0 0 0 20 0 1 0 0 4194304 1024\n",
                pt->pid, pt->name, pt->ppid, pt->pid, pt->pid);
        case 2:  /* cmdline */
            return ksnprintf(buf, cap, "%s", pt->name);
        case 3:  /* maps */
            return ksnprintf(buf, cap,
                "00400000-00800000 r-xp 00000000 00:00 0 /apps/%s\n"
                "7f000000-7f100000 rw-p 00000000 00:00 0 [stack]\n",
                pt->name);
        default: /* comm */
            return ksnprintf(buf, cap, "%s\n", pt->name);
        }
    }
    switch (idx) {
    case 0:  /* /proc/cpuinfo */
        n = ksnprintf(buf, cap,
            "processor\t: 0\n"
            "vendor_id\t: RudyOS\n"
            "model name\t: RudyOS virtual x86_64 CPU\n"
            "cpu MHz\t\t: 1000.000\n"
            "flags\t\t: svm npt\n\n");
        break;
    case 1: { /* /proc/meminfo */
        u64 tot = mem_usable_bytes() / 1024;
        n = ksnprintf(buf, cap,
            "MemTotal:       %u kB\n"
            "MemFree:        %u kB\n"
            "MemAvailable:   %u kB\n"
            "Buffers:        0 kB\n"
            "Cached:         0 kB\n"
            "SwapTotal:      0 kB\n",
            (unsigned)tot, (unsigned)tot, (unsigned)tot);
        break; }
    case 2:  /* /proc/version */
        n = ksnprintf(buf, cap,
                      "Linux version 0.5.0 (RudyOS) #1 SMP x86_64\n");
        break;
    case 3:  /* /proc/uptime */
        n = ksnprintf(buf, cap, "%u.%02u\n",
                      (unsigned)(timer_ms() / 1000),
                      (unsigned)((timer_ms() % 1000) / 10));
        break;
    case 4:  /* /proc/self/status */
        n = ksnprintf(buf, cap,
            "Name:\t%s\n"
            "State:\tR (running)\n"
            "Pid:\t%d\n"
            "PPid:\t%d\n"
            "Uid:\t0\t0\t0\t0\n"
            "Gid:\t0\t0\t0\t0\n",
            t ? t->name : "?", t ? t->pid : 0, t ? t->ppid : 0);
        break;
    case 5: /* /proc/self/stat */
        n = ksnprintf(buf, cap, "%d (busybox) R %d %d 0 0\n",
                      t ? t->pid : 0, t ? t->ppid : 0, t ? t->pid : 0);
        break;
    case 6: /* /proc/self/maps */
        n = ksnprintf(buf, cap,
            "00400000-00800000 r-xp 00000000 00:00 0 /apps/%s\n"
            "01000000-02000000 rw-p 00000000 00:00 0 [heap]\n"
            "02000000-04000000 rw-p 00000000 00:00 0 [mmap]\n"
            "7f000000-7f100000 rw-p 00000000 00:00 0 [stack]\n",
            t ? t->name : "app");
        break;
    case 7: /* /proc/self/cmdline */
        n = ksnprintf(buf, cap, "%s", t ? t->name : "app");
        break;
    case 8: /* /proc/mounts */
        n = ksnprintf(buf, cap,
            "/dev/rfs /disk rfs rw 0 0\n"
            "/dev/disk /ext2 ext2 ro 0 0\n"
            "/dev/disk /fat vfat ro 0 0\n"
            "proc /proc proc ro 0 0\n");
        break;
    case 10: /* /proc/loadavg */
        n = ksnprintf(buf, cap, "0.00 0.00 0.00 1/1 %d\n",
                      t ? t->pid : 0);
        break;
    case 11: /* /proc/stat */
        n = ksnprintf(buf, cap,
            "cpu  0 0 0 0 0 0 0 0 0 0\n"
            "intr 0\nctxt 0\nbtime 0\nprocesses %d\n"
            "procs_running 1\nprocs_blocked 0\n",
            task_count());
        break;
    case 9: { /* /proc/self/fd */
        u32 off = 0;
        int fd;
        n = 0;
        if (t != NULL) {
            for (fd = 0; fd < TASK_MAX_FDS; fd++) {
                const char *kind;
                if (t->fds[fd].kind == FD_FREE) continue;
                switch (t->fds[fd].kind) {
                case FD_STDIO: kind = "stdio"; break;
                case FD_RAMFS: kind = "ramfs"; break;
                case FD_PIPE_R: kind = "pipe-r"; break;
                case FD_PIPE_W: kind = "pipe-w"; break;
                case FD_RFS:   kind = "rfs"; break;
                case FD_EXT2:  kind = "ext2"; break;
                case FD_FAT:   kind = "fat"; break;
                case FD_PROC:  kind = "proc"; break;
                case FD_SOCK:  kind = "sock"; break;
                default:       kind = "?"; break;
                }
                n += ksnprintf(buf + off, cap - off, "%d -> %s\n",
                               fd, kind);
                off = (u32)n;
                if (off >= cap - 1) break;
            }
        }
        break; }
    default:
        n = ksnprintf(buf, cap, "\n");
        break;
    }
    if (n < 0) return 0;
    if ((u32)n >= cap) n = (int)cap - 1;
    return n;
}

/* ----------------------------------------------------------- sys_open/openat */

static u64 sys_open(u64 path_ptr, u64 flags)
{
    char path[RAMFS_MAX_NAME];
    u64 len = 0;
    int rf, slot;

    (void)flags;
    if (!user_range_ok(path_ptr, 1)) return ERR(EFAULT_);
    while (len < sizeof(path) - 1) {
        char c;
        if (copy_from_user(&c, path_ptr + len, 1) != 0) return ERR(EFAULT_);
        path[len++] = c;
        if (c == 0) break;
    }
    path[sizeof(path) - 1] = 0;
    {
        char resolved[RAMFS_MAX_NAME];
        resolve_path(path, resolved, sizeof(resolved));
        memcpy(path, resolved, sizeof(path) < sizeof(resolved) ? sizeof(path)
                                                               : sizeof(resolved));
    }
    if (strncmp(path, "/proc/self/", 11) == 0 && task_current() != NULL &&
        strcmp(path, "/proc/self/fd") != 0) {
        char sbuf[RAMFS_MAX_NAME];
        ksnprintf(sbuf, sizeof(sbuf), "/proc/%d/%s",
                  task_current()->pid, path + 11);
        memcpy(path, sbuf, sizeof(path));
    }

    if (strcmp(path, "/dev/null") == 0 || strcmp(path, "/dev/zero") == 0 ||
        strcmp(path, "/dev/tty") == 0 || strcmp(path, "/dev/random") == 0 ||
        strcmp(path, "/dev/urandom") == 0) {
        slot = fd_slot_alloc(3);
        if (slot < 0) return ERR(EMFILE_);
        task_current()->fds[slot].kind = FD_DEV;
        task_current()->fds[slot].idx =
            path[5] == 'n' ? 0 : (path[5] == 'z' ? 1 :
            (path[5] == 't' ? 2 : 3));
        task_current()->fds[slot].pos = 0;
        task_current()->fds[slot].size = 0;
        task_current()->fds[slot].path[0] = 0;
        return (u64)slot;
    }
    if (strncmp(path, "/proc/", 6) == 0 && is_digits(path + 6))
        return dir_open(path);
    if (strncmp(path, "/proc/", 6) == 0 && path[6] >= '0' && path[6] <= '9') {
        /* /proc/<pid>/<file> */
        const char *q = path + 6;
        int pid = parse_pid(q), file = -1;
        while (*q >= '0' && *q <= '9') q++;
        if (*q == '/') {
            q++;
            if (!strcmp(q, "status")) file = 0;
            else if (!strcmp(q, "stat")) file = 1;
            else if (!strcmp(q, "cmdline")) file = 2;
            else if (!strcmp(q, "maps")) file = 3;
            else if (!strcmp(q, "comm")) file = 4;
        }
        if (strncmp(q, "fdinfo/", 7) == 0) {
            Task *pt = task_get(pid);
            int n = parse_pid(q + 7);
            if (pt == NULL || n < 0 || n >= TASK_MAX_FDS ||
                pt->fds[n].kind == FD_FREE)
                return ERR(ENOENT_);
            if (flags & (0x1u | 0x2u | 0x40u | 0x200u)) return ERR(EROFS_);
            slot = fd_slot_alloc(3);
            if (slot < 0) return ERR(EMFILE_);
            task_current()->fds[slot].kind = FD_PROC;
            task_current()->fds[slot].idx =
                (i16)(PPID_FDINFO_MAGIC | (pid << 5) | n);
            task_current()->fds[slot].pos = 0;
            task_current()->fds[slot].size = 0;
            task_current()->fds[slot].path[0] = 0;
            return (u64)slot;
        }
        if (file < 0 || task_get(pid) == NULL) return ERR(ENOENT_);
        if (flags & (0x1u | 0x2u | 0x40u | 0x200u)) return ERR(EROFS_);
        slot = fd_slot_alloc(3);
        if (slot < 0) return ERR(EMFILE_);
        task_current()->fds[slot].kind = FD_PROC;
        task_current()->fds[slot].idx = (i16)(PPID_FD_MAGIC | (pid << 3) | file);
        task_current()->fds[slot].pos = 0;
        task_current()->fds[slot].size = 0;
        task_current()->fds[slot].path[0] = 0;
        return (u64)slot;
    }
    if (strncmp(path, "/proc/", 6) == 0) {
        int pidx = proc_lookup(path + 6);
        if (pidx < 0) return ERR(ENOENT_);
        if (flags & (0x1u | 0x2u | 0x40u | 0x200u)) return ERR(EROFS_);
        slot = fd_slot_alloc(3);
        if (slot < 0) return ERR(EMFILE_);
        task_current()->fds[slot].kind = FD_PROC;
        task_current()->fds[slot].idx = (i16)pidx;
        task_current()->fds[slot].pos = 0;
        task_current()->fds[slot].size = 0;
        task_current()->fds[slot].path[0] = 0;
        return (u64)slot;
    }

    {   /* /ext2 is the read-only ext2 mount */
        int k = dir_kind_of(path);
        if (k != 0) return dir_open(path);
        if (strncmp(path, "/fat/", 5) == 0) {
            u32 fcluster, fsize;
            if (!fat_ready() || fat_lookup(path + 5, &fcluster, &fsize) != 0)
                return ERR(ENOENT_);
            if (flags & (0x1u | 0x2u | 0x40u | 0x200u)) return ERR(EROFS_);
            slot = fd_slot_alloc(3);
            if (slot < 0) return ERR(EMFILE_);
            task_current()->fds[slot].kind = FD_FAT;
            task_current()->fds[slot].idx = (i16)(fcluster & 0x7FFF);
            task_current()->fds[slot].pos = 0;
            task_current()->fds[slot].path[0] = 0;
            task_current()->fds[slot].size = (i32)fsize;
            return (u64)slot;
        }
        if (strncmp(path, "/ext2/", 6) == 0) {
            u32 einode;
            if (!ext2_vfs_ready() || ext2_vfs_lookup(path + 5, &einode) != 0)
                return ERR(ENOENT_);
            if (flags & (0x1u | 0x2u | 0x40u | 0x200u)) return ERR(EROFS_);
            slot = fd_slot_alloc(3);
            if (slot < 0) return ERR(EMFILE_);
            task_current()->fds[slot].kind = FD_EXT2;
            task_current()->fds[slot].idx = (i16)(einode & 0x7FFF);
            task_current()->fds[slot].pos = 0;
            task_current()->fds[slot].path[0] = 0;
            return (u64)slot;
        }
        if (strncmp(path, "/disk/", 6) == 0) {
            u32 ridx;
            int cr = (flags & 0x40) ? 1 : 0;
            int tr = (flags & 0x200) ? 1 : 0;
            int rc = rfs_open(path + 6, cr, tr, &ridx);
            if (rc != 0) return (u64)(i64)rc;
            slot = fd_slot_alloc(3);
            if (slot < 0) return ERR(EMFILE_);
            task_current()->fds[slot].kind = FD_RFS;
            task_current()->fds[slot].idx = (i16)ridx;
            task_current()->fds[slot].pos = 0;
            task_current()->fds[slot].path[0] = 0;
            return (u64)slot;
        }
    }
    slot = fd_slot_alloc(3);
    if (slot < 0) return ERR(EMFILE_);
    rf = ramfs_open(path, 0);
    if (rf < 0) return (u64)(i64)rf;
    {
        Fd *f = &task_current()->fds[slot];
        u64 i;
        f->kind = FD_RAMFS;
        f->idx = (i16)rf;
        f->pos = 0;
        for (i = 0; i + 1 < sizeof(f->path); i++) {
            f->path[i] = path[i];
            if (path[i] == 0) break;
        }
        f->path[sizeof(f->path) - 1] = 0;
    }
    return (u64)slot;
}

/* -------------------------------------------------------------- sys_close */

static u64 do_unlink_path(const char *path)
{
    if (strncmp(path, "/disk/", 6) == 0) {
        int rc = rfs_unlink(path + 6);
        return rc == 0 ? 0 : (u64)(i64)rc;
    }
    if (strncmp(path, "/ext2/", 6) == 0 || strncmp(path, "/fat/", 5) == 0)
        return ERR(EROFS_);
    return ERR(ENOENT_);
}

static int path_exists_resolved(const char *path)
{
    const u8 *d;
    u32 l;

    if (dir_kind_of(path) != 0) return 1;
    if (strncmp(path, "/proc/", 6) == 0) return proc_lookup(path + 6) >= 0;
    if (ramfs_lookup(path, &d, &l) == 0) return 1;
    if (strncmp(path, "/disk/", 6) == 0) {
        u32 idx;
        return rfs_lookup(path + 6, &idx) == 0;
    }
    if (strncmp(path, "/fat/", 5) == 0) {
        u32 c, s;
        return fat_ready() && fat_lookup(path + 5, &c, &s) == 0;
    }
    if (strncmp(path, "/ext2/", 6) == 0) {
        u32 ino;
        return ext2_vfs_ready() && ext2_vfs_lookup(path + 5, &ino) == 0;
    }
    return 0;
}

static u64 sys_access(u64 path_u, u64 mode)
{
    char path[RAMFS_MAX_NAME], res[RAMFS_MAX_NAME];
    (void)mode;
    if (path_from_user(path_u, path, sizeof(path)) != 0)
        return ERR(EFAULT_);
    resolve_path(path, res, sizeof(res));
    return path_exists_resolved(res) ? 0 : ERR(ENOENT_);
}

static u64 sys_faccessat(u64 dirfd, u64 path_u, u64 mode)
{
    (void)dirfd; (void)mode;
    return sys_access(path_u, mode);
}

static u64 sys_chown(u64 path_u, u64 uid, u64 gid)
{
    char path[RAMFS_MAX_NAME], res[RAMFS_MAX_NAME];
    (void)uid; (void)gid;
    if (path_from_user(path_u, path, sizeof(path)) != 0)
        return ERR(EFAULT_);
    resolve_path(path, res, sizeof(res));
    return path_exists_resolved(res) ? 0 : ERR(ENOENT_);
}

static u64 sys_fchown(u64 fd, u64 uid, u64 gid)
{
    (void)uid; (void)gid;
    return cur_fd(fd) != NULL ? 0 : ERR(EBADF_);
}

static u64 sys_chmod(u64 path_u, u64 mode)
{
    char path[RAMFS_MAX_NAME], res[RAMFS_MAX_NAME];
    (void)mode;
    if (path_from_user(path_u, path, sizeof(path)) != 0)
        return ERR(EFAULT_);
    resolve_path(path, res, sizeof(res));
    /* No permission model: accept the change when the path exists. */
    return path_exists_resolved(res) ? 0 : ERR(ENOENT_);
}

static u64 sys_fchmod(u64 fd, u64 mode)
{
    (void)mode;
    return cur_fd(fd) != NULL ? 0 : ERR(EBADF_);
}

static u64 sys_fchmodat(u64 dirfd, u64 path_u, u64 mode)
{
    (void)dirfd;
    return sys_chmod(path_u, mode);
}

static u64 rfs_copy_rename(const char *from, const char *to)
{
    static u8 buf[4096];
    u32 ridx;
    int rsize, n, w, widx;

    if (rfs_lookup(from, &ridx) != 0) return ERR(ENOENT_);
    rsize = rfs_size(ridx);
    if (rsize < 0) return ERR(EIO_);
    if (rsize > (int)sizeof(buf)) return ERR(EINVAL_);
    n = rfs_read(ridx, 0, buf, (u32)rsize);
    if (n < 0) return ERR(EIO_);
    w = rfs_open(to, 1, 1, &widx);
    if (w != 0) return (u64)(i64)w;
    if (rfs_write(widx, 0, buf, (u32)n) != n) return ERR(EIO_);
    n = rfs_unlink(from);
    return n == 0 ? 0 : (u64)(i64)n;
}

static u64 sys_rename(u64 from_u, u64 to_u)
{
    char from[RAMFS_MAX_NAME], to[RAMFS_MAX_NAME];
    char rf[RAMFS_MAX_NAME], rt[RAMFS_MAX_NAME];

    if (path_from_user(from_u, from, sizeof(from)) != 0 ||
        path_from_user(to_u, to, sizeof(to)) != 0)
        return ERR(EFAULT_);
    resolve_path(from, rf, sizeof(rf));
    resolve_path(to, rt, sizeof(rt));
    if (strncmp(rf, "/disk/", 6) != 0 || strncmp(rt, "/disk/", 6) != 0)
        return ERR(EROFS_);
    return rfs_copy_rename(rf + 6, rt + 6);
}

static u64 sys_renameat(u64 olddir, u64 from_u, u64 newdir, u64 to_u)
{
    (void)olddir; (void)newdir;
    return sys_rename(from_u, to_u);
}

static u64 sys_unlink(u64 path_u)
{
    char path[RAMFS_MAX_NAME], res[RAMFS_MAX_NAME];
    if (path_from_user(path_u, path, sizeof(path)) != 0)
        return ERR(EFAULT_);
    resolve_path(path, res, sizeof(res));
    return do_unlink_path(res);
}

static u64 sys_unlinkat(u64 dirfd, u64 path_u, u64 flags)
{
    (void)dirfd; (void)flags;
    return sys_unlink(path_u);
}

static u64 sys_close(u64 fd)
{
    Fd *f = cur_fd(fd);

    if (f == NULL) {
        if (fd < 3) return 0;     /* the 0/1/2 stdio slots are virtual */
        return ERR(EBADF_);
    }
    if (f->kind == FD_PROC) { /* virtual file: nothing to release */ }
    else if (f->kind == FD_SOCK) {
        pipe_close_end((int)f->idx, 0);
        pipe_close_end((int)f->idx, 1);
    }
    else if (f->kind == FD_FAT) { /* read-only mount: nothing to release */ }
    else if (f->kind == FD_EXT2) { /* read-only mount: nothing to release */ }
    else if (f->kind == FD_RFS) { /* entry stays on disk; only the fd is released */ }
    else if (f->kind == FD_PIPE_R) pipe_close_end(f->idx, 0);
    else if (f->kind == FD_PIPE_W) pipe_close_end(f->idx, 1);
    else if (f->kind == FD_RAMFS) (void)ramfs_close(f->idx);
    fd_release((int)fd);
    return 0;
}

/* Release every descriptor of the exiting process: pipe endpoints must drop
 * their reference counts or the other end sees a closed pipe. */
void syscall_close_all_fds(void)
{
    Task *t = task_current();
    int fd;
    if (t == NULL) return;
    for (fd = 0; fd < TASK_MAX_FDS; fd++) {
        if (t->fds[fd].kind != FD_FREE) (void)sys_close((u64)fd);
    }
}
/* --------------------------------------------------------------- sys_lseek */

static u64 sys_lseek(u64 fd, u64 off, u64 whence)
{
    i64 offset = (i64)off;
    i64 base, target;
    Fd *f = cur_fd(fd);
    int size;

    if (f == NULL) return ERR(EBADF_);
    if (f->kind == FD_PROC) {
        char pbuf[512];
        size = proc_render((int)f->idx, pbuf, sizeof(pbuf));
        switch (whence) {
        case 0: base = 0; break;
        case 1: base = (i64)f->pos; break;
        case 2: base = (i64)size; break;
        default: return ERR(EINVAL_);
        }
        target = base + offset;
        if (target < 0 || target > (i64)size) return ERR(EINVAL_);
        f->pos = (u64)target;
        return (u64)target;
    }
    if (f->kind == FD_FAT) {
        size = (int)f->size;
        switch (whence) {
        case 0: base = 0; break;
        case 1: base = (i64)f->pos; break;
        case 2: base = (i64)size; break;
        default: return ERR(EINVAL_);
        }
        target = base + offset;
        if (target < 0 || target > (i64)size) return ERR(EINVAL_);
        f->pos = (u64)target;
        return (u64)target;
    }
    if (f->kind == FD_EXT2) {
        size = (int)ext2_vfs_size((u32)f->idx);
        switch (whence) {
        case 0: base = 0; break;
        case 1: base = (i64)f->pos; break;
        case 2: base = (i64)size; break;
        default: return ERR(EINVAL_);
        }
        target = base + offset;
        if (target < 0 || target > (i64)size) return ERR(EINVAL_);
        f->pos = (u64)target;
        return (u64)target;
    }
    if (f->kind == FD_RFS) {
        size = (int)rfs_size((u32)f->idx);
        switch (whence) {
        case 0: base = 0; break;
        case 1: base = (i64)f->pos; break;
        case 2: base = (i64)size; break;
        default: return ERR(EINVAL_);
        }
        target = base + offset;
        if (target < 0 || target > (i64)size) return ERR(EINVAL_);
        f->pos = (u64)target;
        return (u64)target;
    }
    if (f->kind != FD_RAMFS) return ERR(ESPIPE_);
    size = ramfs_size(f->idx);
    if (size < 0) return ERR(EBADF_);

    switch (whence) {
    case 0: base = 0; break;                      /* SEEK_SET */
    case 1: base = (i64)f->pos; break;            /* SEEK_CUR */
    case 2: base = (i64)size; break;              /* SEEK_END */
    default: return ERR(EINVAL_);
    }

    /* target = base + offset, without overflowing i64 and with the result
     * kept inside [0, size] (ramfs files are read-only, so seeking past EOF
     * buys nothing). */
    if (offset > 0 && offset > (i64)size - base) return ERR(EINVAL_);
    if (offset < 0 && offset < -base) return ERR(EINVAL_);
    target = base + offset;
    if (target < 0 || target > (i64)size) return ERR(EINVAL_);

    f->pos = (u64)target;
    return (u64)target;
}

/* -------------------------------------------------------------- dup / dup2 */

static u64 sys_dup(u64 fd)
{
    Fd *src = cur_fd(fd);
    int slot;
    if (src == NULL) return ERR(EBADF_);
    slot = fd_slot_alloc(3);
    if (slot < 0) return ERR(EMFILE_);
    task_current()->fds[slot] = *src;
    if (src->kind == FD_PIPE_R) pipe_ref(src->idx, 0);
    else if (src->kind == FD_PIPE_W) pipe_ref(src->idx, 1);
    return (u64)slot;
}

static u64 sys_dup2(u64 oldfd, u64 newfd)
{
    Fd *src = cur_fd(oldfd);
    Task *t = task_current();
    if (src == NULL) return ERR(EBADF_);
    if (newfd >= TASK_MAX_FDS) return ERR(EBADF_);
    if (newfd == oldfd) return newfd;
    if (t->fds[newfd].kind != FD_FREE) (void)sys_close(newfd);
    t->fds[newfd] = *src;          /* replaces whatever was there */
    if (src->kind == FD_PIPE_R) pipe_ref(src->idx, 0);
    else if (src->kind == FD_PIPE_W) pipe_ref(src->idx, 1);
    return newfd;
}

/* --------------------------------------------------------------- sys_fcntl */

#define F_DUPFD_  0
#define F_GETFD_  1
#define F_SETFD_  2
#define F_GETFL_  3
#define F_SETFL_  4

static u64 sys_fcntl(u64 fd, u64 cmd, u64 arg)
{
    Fd *f = cur_fd(fd);
    if (f == NULL) return ERR(EBADF_);
    switch (cmd) {
    case F_DUPFD_:
        {
            int slot = fd_slot_alloc((int)(arg < 3 ? 3 : arg));
            if (slot < 0) return ERR(EMFILE_);
            task_current()->fds[slot] = *f;
            return (u64)slot;
        }
    case F_GETFD_:
    case F_SETFD_:
    case F_GETFL_:
    case F_SETFL_:
        return 0;
    default:
        return ERR(EINVAL_);
    }
}

/* ------------------------------------------------------------------ pipes */

/* ------------------------- AF_UNIX path sockets (bind/listen/accept/connect) */

#define MAX_UNIX_LISTENERS 4
typedef struct {
    int used;
    int fd;
    int pid;
    int pending;            /* pipe id of the queued connection, -1 when none */
    char path[48];
} UnixListener;

static UnixListener g_unixl[MAX_UNIX_LISTENERS];

static int unix_addr_path(u64 addr_u, u64 len, char *out, u32 cap)
{
    u8 raw[64];
    u16 fam;
    u32 n;

    if (len < 3 || len > sizeof(raw)) return -1;
    if (copy_from_user(raw, addr_u, len) != 0) return -1;
    memcpy(&fam, raw, 2);
    if (fam != 1) return -1;                 /* AF_UNIX */
    n = (u32)(len - 2);
    if (n >= cap) n = cap - 1;
    memcpy(out, raw + 2, n);
    out[n] = 0;
    return 0;
}

static UnixListener *unix_listener_of(int fd)
{
    Task *tk = task_current();
    int i;
    if (tk == NULL) return NULL;
    for (i = 0; i < MAX_UNIX_LISTENERS; i++) {
        if (g_unixl[i].used && g_unixl[i].fd == fd)
            return &g_unixl[i];
    }
    return NULL;
}

static u64 sys_socket(u64 domain, u64 type, u64 proto)
{
    int id, slot;

    (void)proto;
    if (domain != 1 || type != 1) return ERR(EINVAL_);
    id = pipe_alloc();
    if (id < 0) return ERR(EMFILE_);
    slot = fd_slot_alloc(3);
    if (slot < 0) { pipe_close_end(id, 0); pipe_close_end(id, 1); return ERR(EMFILE_); }
    task_current()->fds[slot].kind = FD_SOCK;
    task_current()->fds[slot].idx = (i16)id;
    task_current()->fds[slot].pos = 0;
    task_current()->fds[slot].size = 0;
    task_current()->fds[slot].path[0] = 0;
    return (u64)slot;
}

static u64 sys_bind(u64 fd, u64 addr_u, u64 len)
{
    Fd *f = cur_fd(fd);
    UnixListener *l;

    if (f == NULL || f->kind != FD_SOCK) return ERR(EBADF_);
    l = unix_listener_of((int)fd);
    if (l == NULL) {
        int i;
        for (i = 0; i < MAX_UNIX_LISTENERS; i++) {
            if (!g_unixl[i].used) { l = &g_unixl[i]; break; }
        }
        if (l == NULL) return ERR(EMFILE_);
        l->used = 1;
        l->fd = (int)fd;
        l->pid = task_current()->pid;
        l->pending = -1;
    }
    if (unix_addr_path(addr_u, len, l->path, sizeof(l->path)) != 0)
        return ERR(EINVAL_);
    return 0;
}

static u64 sys_listen(u64 fd, u64 backlog)
{
    (void)backlog;
    if (unix_listener_of((int)fd) == NULL) return ERR(EINVAL_);
    return 0;
}

static u64 sys_connect(u64 fd, u64 addr_u, u64 len)
{
    Fd *f = cur_fd(fd);
    char path[48];
    int id, i;

    if (f == NULL || f->kind != FD_SOCK) return ERR(EBADF_);
    if (unix_addr_path(addr_u, len, path, sizeof(path)) != 0)
        return ERR(EINVAL_);
    for (i = 0; i < MAX_UNIX_LISTENERS; i++) {
        if (g_unixl[i].used && strcmp(g_unixl[i].path, path) == 0) {
            if (g_unixl[i].pending >= 0) return ERR(EAGAIN_);
            id = pipe_alloc();
            if (id < 0) return ERR(EMFILE_);
            f->idx = (i16)id;
            f->pos = 0;
            g_unixl[i].pending = id;
            return 0;
        }
    }
    return ERR(ENOENT_);
}

static u64 sys_getpeername(u64 fd, u64 addr_u, u64 len_u)
{
    Fd *f = cur_fd(fd);
    u8 addr[4];
    u32 len = 2;

    if (f == NULL || f->kind != FD_SOCK) return ERR(ENOTCONN_);
    if (addr_u != 0) {
        memset(addr, 0, sizeof(addr));
        addr[0] = 1;                         /* AF_UNIX */
        if (copy_to_user(addr_u, addr, 2) != 0) return ERR(EFAULT_);
    }
    if (len_u != 0 && user_range_ok(len_u, 4)) {
        if (copy_to_user(len_u, &len, 4) != 0) return ERR(EFAULT_);
    }
    return 0;
}

static u64 sys_shutdown(u64 fd, u64 how)
{
    Fd *f = cur_fd(fd);

    if (f == NULL || f->kind != FD_SOCK) return ERR(ENOTCONN_);
    if (how == 1 || how == 2) {              /* SHUT_WR / SHUT_RDWR */
        pipe_close_end((int)f->idx, 1);
    }
    if (how == 0 || how == 2) {              /* SHUT_RD / SHUT_RDWR */
        pipe_close_end((int)f->idx, 0);
    }
    return 0;
}

static u64 sys_getsockname(u64 fd, u64 addr_u, u64 len_u)
{
    UnixListener *l = unix_listener_of((int)fd);
    u8 addr[64];
    u32 len = 0;

    if (l == NULL) return ERR(ENOTCONN_);
    if (addr_u != 0) {
        memset(addr, 0, sizeof(addr));
        addr[0] = 1;                         /* AF_UNIX */
        {
            u32 n = (u32)strlen(l->path);
            if (n > 47) n = 47;
            memcpy(addr + 2, l->path, n);
            len = 2 + n + 1;
        }
        if (!user_range_ok(addr_u, len)) return ERR(EFAULT_);
        if (copy_to_user(addr_u, addr, len) != 0) return ERR(EFAULT_);
    }
    if (len_u != 0 && user_range_ok(len_u, 4)) {
        if (copy_to_user(len_u, &len, 4) != 0) return ERR(EFAULT_);
    }
    return 0;
}

static u64 sys_accept(u64 fd, u64 addr_u, u64 len)
{
    UnixListener *l = unix_listener_of((int)fd);
    int slot;
    u8 addr[16];

    (void)len;
    if (l == NULL) return ERR(EINVAL_);
    if (l->pending < 0) return ERR(EAGAIN_);
    slot = fd_slot_alloc(3);
    if (slot < 0) return ERR(EMFILE_);
    task_current()->fds[slot].kind = FD_SOCK;
    task_current()->fds[slot].idx = (i16)l->pending;
    task_current()->fds[slot].pos = 0;
    task_current()->fds[slot].size = 0;
    task_current()->fds[slot].path[0] = 0;
    l->pending = -1;
    if (addr_u != 0 && user_range_ok(addr_u, 16)) {
        memset(addr, 0, sizeof(addr));
        addr[0] = 1;                        /* sa_family = AF_UNIX */
        (void)copy_to_user(addr_u, addr, sizeof(addr));
    }
    return (u64)slot;
}

/* futex with a real waiter table: FUTEX_WAIT blocks and FUTEX_WAKE readies
 * the matching waiters. A kernel-side selftest verifies the queue. */
#define MAX_FUTEX_WAITERS 8
typedef struct {
    int used;
    u64 uaddr;
} FutexWaiter;
static FutexWaiter g_futex_waiters[MAX_FUTEX_WAITERS];

static u64 sys_futex(u64 uaddr, u64 op, u64 val, u64 timeout_u, u64 uaddr2,
                     u64 val3)
{
    u32 cur = 0;
    u32 cmd = (u32)(op & 0x7Fu);
    u64 deadline = 0;

    (void)uaddr2; (void)val3;
    if (!user_range_ok(uaddr, 4)) return ERR(EFAULT_);
    if (cmd == 0) {                                  /* FUTEX_WAIT */
        if (copy_from_user(&cur, uaddr, 4) != 0) return ERR(EFAULT_);
        if (cur != (u32)val) return ERR(EAGAIN_);
        if (timeout_u != 0 && user_range_ok(timeout_u, 16)) {
            i64 ts[2];
            if (copy_from_user(ts, timeout_u, 16) != 0) return ERR(EFAULT_);
            deadline = timer_ms() + (u64)(ts[0] * 1000 + ts[1] / 1000000);
        }
        if (deadline != 0) {
            /* Timeout waits poll cooperatively: the cooperative scheduler has no
             * timer-driven wake queue yet, and blocking here could outlive the
             * deadline. A bounded spin keeps it safe. */
            u64 spins = 2000000;
            for (;;) {
                if (copy_from_user(&cur, uaddr, 4) != 0) return ERR(EFAULT_);
                if (cur != (u32)val) return 0;
                if (timer_ms() >= deadline) return ERR(ETIMEDOUT_);
                if (spins-- == 0) return ERR(ETIMEDOUT_);
                task_yield();
            }
        }
        for (;;) {
            int i, slot = -1;
            for (i = 0; i < MAX_FUTEX_WAITERS; i++) {
                if (!g_futex_waiters[i].used) { slot = i; break; }
            }
            if (slot < 0) return ERR(EAGAIN_);
            g_futex_waiters[slot].used = 1;
            g_futex_waiters[slot].uaddr = uaddr;
            task_block(WAIT_FUTEX, slot);
            g_futex_waiters[slot].used = 0;
            if (copy_from_user(&cur, uaddr, 4) != 0) return ERR(EFAULT_);
            if (cur != (u32)val) return 0;
        }
    }
    if (cmd == 1) {                                  /* FUTEX_WAKE */
        u32 woken = 0;
        int i;
        for (i = 0; i < MAX_FUTEX_WAITERS && woken < (u32)val; i++) {
            if (g_futex_waiters[i].used && g_futex_waiters[i].uaddr == uaddr) {
                g_futex_waiters[i].used = 0;
                task_wake_futex(i);
                woken++;
            }
        }
        return (u64)woken;
    }
    return ERR(ENOSYS_);
}

/* ---- kernel-context selftest: a task blocks on the queue, the boot task
 * sets the word and wakes it. No user threads are involved. */
static volatile u32 g_ft_word;
static volatile int g_ft_waiter_ran;

static u64 futex_slot_for(u64 uaddr)
{
    int i;
    for (i = 0; i < MAX_FUTEX_WAITERS; i++) {
        if (g_futex_waiters[i].used && g_futex_waiters[i].uaddr == uaddr)
            return (u64)i;
    }
    return (u64)-1;
}

static void futex_test_waiter(void *arg)
{
    int slot;
    (void)arg;
    for (slot = 0; slot < MAX_FUTEX_WAITERS; slot++) {
        if (!g_futex_waiters[slot].used) break;
    }
    if (slot >= MAX_FUTEX_WAITERS) { g_ft_waiter_ran = -1; return; }
    g_futex_waiters[slot].used = 1;
    g_futex_waiters[slot].uaddr = (u64)(usize)&g_ft_word;
    task_block(WAIT_FUTEX, slot);
    g_futex_waiters[slot].used = 0;
    g_ft_waiter_ran = (g_ft_word == 1) ? 1 : -2;
}

void futex_selftest(void)
{
    Task *t;
    int spins = 200000;
    u64 slot;

    g_ft_word = 0;
    g_ft_waiter_ran = 0;
    t = task_create("futex-waiter", futex_test_waiter, NULL);
    if (t == NULL) {
        kprintf("futex       : SKIP (no free task)\n");
        return;
    }
    /* wait until the waiter has registered itself and blocked */
    while (spins-- > 0) {
        slot = futex_slot_for((u64)(usize)&g_ft_word);
        if (slot != (u64)-1) break;
        task_yield();
    }
    if (slot == (u64)-1) {
        kprintf("futex       : FAIL (waiter never queued)\n");
        return;
    }
    g_ft_word = 1;
    task_wake_futex((int)slot);
    spins = 200000;
    while (spins-- > 0 && g_ft_waiter_ran == 0) task_yield();
    if (g_ft_waiter_ran == 1)
        kprintf("futex       : waiter queue PASS (block/wake round trip)\n");
    else
        kprintf("futex       : FAIL (waiter exit=%d)\n", g_ft_waiter_ran);
}

static u64 sys_socketpair(u64 domain, u64 type, u64 proto, u64 sv_u)
{
    int id, s0, s1;
    u32 fds[2];

    (void)proto;
    if (domain != 1 || type != 1) return ERR(EINVAL_);   /* AF_UNIX, SOCK_STREAM */
    if (!user_range_ok(sv_u, 8)) return ERR(EFAULT_);
    id = pipe_alloc();
    if (id < 0) return ERR(EMFILE_);
    /* Two endpoints, each holding a read and a write reference. */
    pipe_ref(id, 0);
    pipe_ref(id, 1);
    s0 = fd_slot_alloc(3);
    s1 = fd_slot_alloc(3);
    if (s0 < 0 || s1 < 0) {
        if (s0 >= 0) fd_release(s0);
        if (s1 >= 0) fd_release(s1);
        pipe_close_end(id, 0);
        pipe_close_end(id, 1);
        return ERR(EMFILE_);
    }
    task_current()->fds[s0].kind = FD_SOCK;
    task_current()->fds[s0].idx = (i16)id;
    task_current()->fds[s0].pos = 0;
    task_current()->fds[s0].size = 0;
    task_current()->fds[s0].path[0] = 0;
    task_current()->fds[s1].kind = FD_SOCK;
    task_current()->fds[s1].idx = (i16)id;
    task_current()->fds[s1].pos = 0;
    task_current()->fds[s1].size = 0;
    task_current()->fds[s1].path[0] = 0;
    fds[0] = (u32)s0;
    fds[1] = (u32)s1;
    if (copy_to_user(sv_u, fds, 8) != 0) return ERR(EFAULT_);
    return 0;
}

static u64 sys_sendto(u64 fd, u64 buf, u64 len, u64 flags, u64 addr, u64 alen)
{
    Fd *f = cur_fd(fd);
    char tmp[512];
    u32 take;
    int n;

    (void)flags; (void)addr; (void)alen;
    if (f == NULL || f->kind != FD_SOCK) return ERR(ENOTTY_);
    if (len > sizeof(tmp)) len = sizeof(tmp);
    take = (u32)len;
    if (take && copy_from_user(tmp, buf, take) != 0) return ERR(EFAULT_);
    n = pipe_write_fd((int)f->idx, tmp, take);
    if (n < 0) return ERR(-n);
    return (u64)n;
}

static u64 sys_recvfrom(u64 fd, u64 buf, u64 len, u64 flags, u64 addr, u64 alen)
{
    Fd *f = cur_fd(fd);
    char tmp[512];
    u32 take;
    int n;

    (void)flags; (void)addr; (void)alen;
    if (f == NULL || f->kind != FD_SOCK) return ERR(ENOTTY_);
    if (len > sizeof(tmp)) len = sizeof(tmp);
    take = (u32)len;
    n = pipe_read_fd((int)f->idx, tmp, take);
    if (n < 0) return ERR(-n);
    if (n == 0) return 0;
    if (copy_to_user(buf, tmp, (u64)n) != 0) return ERR(EFAULT_);
    return (u64)n;
}

static u64 sys_pipe2(u64 fds_u, u64 flags)
{
    int id, rd, wr;
    u32 pair[2];
    (void)flags;

    id = pipe_alloc();
    if (id < 0) return ERR(EMFILE_);
    rd = fd_slot_alloc(3);
    if (rd < 0) { pipe_close_end(id, 0); pipe_close_end(id, 1); return ERR(EMFILE_); }
    task_current()->fds[rd].kind = FD_PIPE_R;
    task_current()->fds[rd].idx = (i16)id;
    wr = fd_slot_alloc(3);
    if (wr < 0) { fd_release(rd); pipe_close_end(id, 0); pipe_close_end(id, 1); return ERR(EMFILE_); }
    task_current()->fds[wr].kind = FD_PIPE_W;
    task_current()->fds[wr].idx = (i16)id;

    pair[0] = (u32)rd;
    pair[1] = (u32)wr;
    if (copy_to_user(fds_u, pair, sizeof(pair)) != 0) {
        sys_close((u64)rd);
        sys_close((u64)wr);
        return ERR(EFAULT_);
    }
    return 0;
}

/* --------------------------------------------------------------- sys_fstat */

/* x86-64 Linux `struct stat` (144 bytes), which is what musl passes through:
 *   0 st_dev, 8 st_ino, 16 st_nlink, 24 st_mode, 28 st_uid, 32 st_gid,
 *   36 pad, 40 st_rdev, 48 st_size, 56 st_blksize, 64 st_blocks,
 *   72..120 atime/mtime/ctime + nsec, 120..144 reserved. */
typedef struct {
    u64 st_dev;
    u64 st_ino;
    u64 st_nlink;
    u32 st_mode;
    u32 st_uid;
    u32 st_gid;
    u32 pad0;
    u64 st_rdev;
    i64 st_size;
    i64 st_blksize;
    i64 st_blocks;
    u64 st_atime;
    u64 st_atime_nsec;
    u64 st_mtime;
    u64 st_mtime_nsec;
    u64 st_ctime;
    u64 st_ctime_nsec;
    i64 unused0;
    i64 unused1;
    i64 unused2;
} __attribute__((packed)) KernelStat;

_Static_assert(sizeof(KernelStat) == 144, "Linux x86-64 struct stat is 144 bytes");

#define S_IFIFO_ 0x1000u
#define S_IFCHR_ 0x2000u
#define S_IFDIR_ 0x4000u
#define S_IFREG_ 0x8000u

static void stat_fill(KernelStat *st)
{
    memset(st, 0, sizeof(*st));
    st->st_nlink = 1;
    st->st_blksize = 4096;
}

static int stat_fd(KernelStat *st, u64 fd)
{
    Fd *f = cur_fd(fd);

    if (f == NULL) return -EBADF_;
    stat_fill(st);
    if (f->kind == FD_RAMFS) {
        int sz = ramfs_size(f->idx);
        st->st_ino = (u64)(f->idx + 10);
        st->st_mode = S_IFREG_ | 0444u;
        st->st_size = sz < 0 ? 0 : (i64)sz;
        st->st_blocks = (st->st_size + 511) / 512;
    } else if (f->kind == FD_FAT) {
        st->st_ino = 400 + (u64)f->idx;
        st->st_mode = S_IFREG_ | 0644u;
        st->st_size = (i64)f->size;
        st->st_blocks = (st->st_size + 511) / 512;
    } else if (f->kind == FD_EXT2) {
        st->st_ino = 300 + (u64)f->idx;
        st->st_mode = S_IFREG_ | 0644u;
        st->st_size = (i64)ext2_vfs_size((u32)f->idx);
        st->st_blocks = (st->st_size + 511) / 512;
    } else if (f->kind == FD_PROC) {
        char pbuf[512];
        st->st_ino = 500 + (u64)f->idx;
        st->st_mode = S_IFREG_ | 0444u;
        st->st_size = (i64)proc_render((int)f->idx, pbuf, sizeof(pbuf));
        st->st_blocks = (st->st_size + 511) / 512;
    } else if (f->kind == FD_RFS) {
        st->st_ino = 200 + (u64)f->idx;
        st->st_mode = S_IFREG_ | 0644u;
        st->st_size = (i64)rfs_size((u32)f->idx);
        st->st_blocks = (st->st_size + 511) / 512;
    } else if (f->kind == FD_PIPE_R || f->kind == FD_PIPE_W) {
        st->st_ino = 100 + (u64)f->idx;
        st->st_mode = S_IFIFO_ | 0600u;
    } else {
        st->st_ino = fd + 1;
        st->st_mode = S_IFCHR_ | 0600u;
    }
    return 0;
}

static u64 sys_fstat(u64 fd, u64 st_u)
{
    KernelStat st;
    int rc;

    if (!user_range_ok(st_u, sizeof(st))) return ERR(EFAULT_);
    rc = stat_fd(&st, fd);
    if (rc < 0) return (u64)(i64)rc;
    if (copy_to_user(st_u, &st, sizeof(st)) != 0) return ERR(EFAULT_);
    return 0;
}

/* ----------------------------------------------------------- sys_newfstatat */

#define AT_EMPTY_PATH_ 0x1000u

static u64 sys_newfstatat(u64 dirfd, u64 path_u, u64 st_u, u64 flags)
{
    char path[RAMFS_MAX_NAME];
    KernelStat st;

    if (!user_range_ok(st_u, sizeof(st))) return ERR(EFAULT_);
    if (!user_range_ok(path_u, 1)) return ERR(EFAULT_);
    if (path_from_user(path_u, path, sizeof(path)) != 0) return ERR(EFAULT_);

    if (path[0] == 0) {
        int rc;
        if ((flags & AT_EMPTY_PATH_) == 0) return ERR(ENOENT_);
        rc = stat_fd(&st, dirfd);
        if (rc < 0) return (u64)(i64)rc;
        if (copy_to_user(st_u, &st, sizeof(st)) != 0) return ERR(EFAULT_);
        return 0;
    }
    return stat_path_kernel(path, st_u);
}

/* ------------------------------------------------------------ sys_clock_gettime */

static u64 sys_clock_gettime(u64 clk, u64 ts_u)
{
    u64 ms;

    /* CLOCK_REALTIME(0), MONOTONIC(1), PROCESS_CPUTIME(2), THREAD_CPUTIME(3):
     * RudyOS has one process, one thread and no RTC epoch, so all four read
     * the same monotonic millisecond counter. */
    if (clk > 3) return ERR(EINVAL_);
    if (ts_u == 0) return ERR(EFAULT_);
    if (!user_range_ok(ts_u, 16)) return ERR(EFAULT_);

    ms = timer_ms();
    if (user_write_u64(ts_u, ms / 1000u) != 0) return ERR(EFAULT_);
    if (user_write_u64(ts_u + 8, (ms % 1000u) * 1000000u) != 0)
        return ERR(EFAULT_);
    return 0;
}

static u64 sys_gettimeofday(u64 tv_u, u64 tz_u)
{
    u64 ms;

    if (tv_u != 0) {
        if (!user_range_ok(tv_u, 16)) return ERR(EFAULT_);
        ms = timer_ms();
        if (user_write_u64(tv_u, ms / 1000u) != 0) return ERR(EFAULT_);
        if (user_write_u64(tv_u + 8, (ms % 1000u) * 1000u) != 0)
            return ERR(EFAULT_);
    }
    if (tz_u != 0) {
        /* The kernel never reports a timezone; musl accepts a zeroed one. */
        if (user_zero(tz_u, 8) != 0) return ERR(EFAULT_);
    }
    return 0;
}

/* ---------------------------------------------------------------- sys_uname */

#define UTS_FIELD_LEN 65

static u64 sys_uname(u64 buf_u)
{
    static char uts[6 * UTS_FIELD_LEN];
    static const struct { u32 field; const char *text; } fields[] = {
        { 0, "Linux" },
        { 1, "rudyos" },
        { 2, "0.5.42" },
        { 3, "RudyOS 0.5.42" },
        { 4, "x86_64" }
    };
    u32 i;

    if (!user_range_ok(buf_u, sizeof(uts))) return ERR(EFAULT_);
    memset(uts, 0, sizeof(uts));
    for (i = 0; i < sizeof(fields) / sizeof(fields[0]); i++) {
        const char *s = fields[i].text;
        char *dst = uts + (usize)fields[i].field * UTS_FIELD_LEN;
        while (*s && (usize)(dst - (uts + (usize)fields[i].field * UTS_FIELD_LEN))
                      < UTS_FIELD_LEN - 1)
            *dst++ = *s++;
    }
    if (copy_to_user(buf_u, uts, sizeof(uts)) != 0) return ERR(EFAULT_);
    return 0;
}

/* ------------------------------------------------------------- sys_getrandom */

static u64 g_rng_state;

static u64 rng_next(void)
{
    u64 x = g_rng_state;
    if (x == 0) {
        /* Seed once from the PIT tick counter; ticks keep changing while the
         * kernel runs, so two processes would not share a stream. */
        x = timer_ticks() ^ (timer_ms() << 17) ^ 0x9E3779B97F4A7C15ULL;
        if (x == 0) x = 1;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_rng_state = x;
    return x;
}

static u64 sys_getrandom(u64 buf_u, u64 len, u64 flags)
{
    u8 tmp[256];
    u64 n, i, packed = 0;
    int have = 0;

    (void)flags;
    if (len == 0) return 0;
    n = (len > sizeof(tmp)) ? (u64)sizeof(tmp) : len;
    for (i = 0; i < n; i++) {
        if (!have) {
            packed = rng_next();
            have = 8;
        }
        tmp[i] = (u8)(packed & 0xFFu);
        packed >>= 8;
        have--;
    }
    if (copy_to_user(buf_u, tmp, n) != 0) return ERR(EFAULT_);
    return n;
}

/* ------------------------------------------------------------- sys_arch_prctl */

#define ARCH_SET_FS_ 0x1002u
#define ARCH_GET_FS_ 0x1003u
#define MSR_FS_BASE  0xC0000100u

static u64 sys_arch_prctl(u64 code, u64 addr)
{
    switch (code) {
    case ARCH_SET_FS_:
        /* The kernel never uses %fs (no per-CPU data, no TLS), so the user's
         * FS base can live in the MSR across syscalls and interrupts. */
        wrmsr_u64(MSR_FS_BASE, addr);
        return 0;
    case ARCH_GET_FS_:
        if (!user_range_ok(addr, 8)) return ERR(EFAULT_);
        if (copy_to_user(addr, &(u64){ rdmsr_u64(MSR_FS_BASE) }, 8) != 0)
            return ERR(EFAULT_);
        return 0;
    default:
        return ERR(EINVAL_);
    }
}

/* --------------------------------------------------------------- sys_mmap */
#define BRK_BASE_   0x00600000ULL
#define BRK_LIMIT_  0x01000000ULL
#define MMAP_BASE_  0x20000000ULL   /* above the physical frame pool */
#define MMAP_LIMIT_ 0x24000000ULL

#define MAP_FIXED_  0x10u
#define MMAP_SLOTS  32

static u64 g_brk;
static u64 g_mmap_next = MMAP_BASE_;
static u64 g_user_first_ms;
static u64 g_map_addr[MMAP_SLOTS];
static u64 g_map_len[MMAP_SLOTS];
static u8  g_map_used[MMAP_SLOTS];

/* Called by elf_launch() before every ring-3 entry: a fresh user process gets a
 * fresh heap, a fresh mmap window and a fresh watchdog budget. */
void syscall_user_begin(void)
{
    int i;
    g_brk = 0;
    g_mmap_next = MMAP_BASE_;
    g_user_first_ms = 0;
    for (i = 0; i < MMAP_SLOTS; i++) {
        g_map_used[i] = 0;
        g_map_addr[i] = 0;
        g_map_len[i] = 0;
    }
}

/* v0.4: heap/mmap/watchdog cursors are per process. The cooperative scheduler
 * saves the outgoing task's values and restores the incoming task's ones. */
void syscall_state_save(u64 *brk, u64 *mmap_next, u64 *first_ms)
{
    *brk = g_brk;
    *mmap_next = g_mmap_next;
    *first_ms = g_user_first_ms;
}

void syscall_state_load(u64 brk, u64 mmap_next, u64 first_ms)
{
    g_brk = brk;
    g_mmap_next = mmap_next;
    g_user_first_ms = first_ms;
}

static u64 page_align(u64 v)
{
    if (v > ~0ULL - 0xFFFu) return 0;
    return (v + 0xFFFu) & ~0xFFFu;
}

static u64 sys_brk(u64 req)
{
    Task *t = task_current();
    u64 base = (t != NULL && t->brk_base != 0) ? t->brk_base : BRK_BASE_;
    u64 limit = (t != NULL && t->brk_limit != 0) ? t->brk_limit : BRK_LIMIT_;

    if (g_brk == 0) g_brk = base;
    if (req == 0) return g_brk;
    if (req < base || req > limit) return g_brk;

    if (req > g_brk) {
        /* user_map() rounds the range out to whole 2 MiB pages. */
        if (proc_user_map(g_brk, req - g_brk, 1) != 0) return g_brk;
    }
    g_brk = req;                        /* shrinking just moves the break */
    return g_brk;
}

#define SHM_SLOTS 4
static struct { u64 va; u64 phys; int owner; } g_shm[SHM_SLOTS];

/* Returns the physical 2 MiB frame backing a shared mmap VA, or 0. */
u64 shm_phys_for(u64 va, int owner_pid)
{
    int i;
    for (i = 0; i < SHM_SLOTS; i++) {
        if (g_shm[i].phys != 0 && g_shm[i].owner == owner_pid &&
            va >= g_shm[i].va && va < g_shm[i].va + PAGING_2M)
            return g_shm[i].phys;
    }
    return 0;
}

static u64 sys_mmap(u64 addr, u64 len, u64 prot, u64 flags, u64 fd, u64 off)
{
    u64 rlen, base;
    int i;

    (void)prot;
    (void)fd;                           /* every mapping is anonymous */
    (void)off;
    if (len == 0) return ERR(EINVAL_);
    rlen = page_align(len);
    if (rlen == 0 || rlen > MMAP_LIMIT_ - MMAP_BASE_) return ERR(ENOMEM_);

    if ((flags & 0x1u) && !(flags & MAP_FIXED_)) {
        /* MAP_SHARED|MAP_ANONYMOUS: one 2 MiB frame, mapped identically in
         * every process that forks from here (see shm_phys_for/copy_user_pages). */
        u64 phys, sbase;
        if (g_mmap_next < MMAP_BASE_) g_mmap_next = MMAP_BASE_;
        sbase = (g_mmap_next + (PAGING_2M - 1)) & ~(PAGING_2M - 1);
        if (sbase < MMAP_BASE_ || sbase + PAGING_2M > MMAP_LIMIT_)
            return ERR(ENOMEM_);
        phys = paging_alloc_2m();
        if (phys == 0) return ERR(ENOMEM_);
        memset(paging_map_phys(phys), 0, (usize)PAGING_2M);
        if (paging_map_2m(task_current()->cr3, sbase, phys, 1) != 0) {
            paging_free_2m(phys);
            return ERR(ENOMEM_);
        }
        for (i = 0; i < SHM_SLOTS; i++) {
            if (g_shm[i].phys == 0) break;
        }
        if (i == SHM_SLOTS) {
            paging_free_2m(phys);
            return ERR(ENOMEM_);
        }
        g_shm[i].va = sbase;
        g_shm[i].phys = phys;
        g_shm[i].owner = task_current()->pid;
        g_mmap_next = sbase + PAGING_2M;
        return sbase;
    }

    if (flags & MAP_FIXED_) {
        /* musl maps a PROT_NONE guard page exactly at the brk base.  Accept any
         * page-aligned address inside the managed user window (heap + mmap),
         * map it and remember it.  Addresses that would overlap the loaded ELF
         * image (below 0x00600000) or leave the window are rejected. */
        if (addr & 0xFFFu) return ERR(EINVAL_);
        if (addr < 0x00600000ULL || addr >= MMAP_LIMIT_ ||
            rlen > MMAP_LIMIT_ - addr)
            return ERR(ENOMEM_);
        if (proc_user_map(addr, rlen, 1) != 0) return ERR(ENOMEM_);
        for (i = 0; i < MMAP_SLOTS; i++) {
            if (!g_map_used[i]) {
                g_map_used[i] = 1;
                g_map_addr[i] = addr;
                g_map_len[i] = rlen;
                break;
            }
        }
        return addr;
    }

    if (g_mmap_next > MMAP_LIMIT_ || rlen > MMAP_LIMIT_ - g_mmap_next)
        return ERR(ENOMEM_);
    if (g_mmap_next < MMAP_BASE_) g_mmap_next = MMAP_BASE_;
    base = g_mmap_next;
    if (proc_user_map(base, rlen, 1) != 0) return ERR(ENOMEM_);
    g_mmap_next += rlen;

    for (i = 0; i < MMAP_SLOTS; i++) {
        if (!g_map_used[i]) {
            g_map_used[i] = 1;
            g_map_addr[i] = base;
            g_map_len[i] = rlen;
            break;
        }
    }
    return base;
}

static u64 sys_munmap(u64 addr, u64 len)
{
    int i;

    (void)len;
    for (i = 0; i < MMAP_SLOTS; i++) {
        if (g_map_used[i] && addr >= g_map_addr[i] &&
            addr - g_map_addr[i] < g_map_len[i])
            g_map_used[i] = 0;
    }
    /* Pages stay user-accessible: two small mappings can share one 2 MiB
     * page, so clearing U/S here could revoke a live neighbour. */
    return 0;
}

static u64 sys_mprotect(u64 addr, u64 len, u64 prot)
{
    (void)prot;
    if (len == 0) return 0;
    if (!user_range_ok(addr, len)) return ERR(EINVAL_);
    return 0;
}

/* --------------------------------------------------------- sigaction family
 *
 * v0.5: real implementations live in kernel/signal.c (per-task handlers, frame
 * building and rt_sigreturn). These thin wrappers disappeared with the stubs.
 */

/* ----------------------------------------------------------- readv / writev */

#define IOV_MAX_ 1024u

static u64 sys_writev(u64 fd, u64 iov_u, u64 cnt)
{
    u64 i, total = 0;

    if (cnt > IOV_MAX_) return ERR(EINVAL_);
    if (cnt != 0 && !user_range_ok(iov_u, cnt * 16)) return ERR(EFAULT_);

    for (i = 0; i < cnt; i++) {
        u64 base, len, done = 0;

        if (copy_from_user(&base, iov_u + i * 16, 8) != 0)
            return ERR(EFAULT_);
        if (copy_from_user(&len, iov_u + i * 16 + 8, 8) != 0)
            return ERR(EFAULT_);
        while (done < len) {
            u64 chunk = len - done;
            u64 r;
            if (chunk > 512) chunk = 512;
            r = sys_write(fd, base + done, chunk);
            if ((i64)r < 0) return (total == 0) ? r : total;
            if (r == 0) break;
            total += r;
            done += r;
        }
    }
    return total;
}

static u64 sys_readv(u64 fd, u64 iov_u, u64 cnt)
{
    u64 i, total = 0;

    if (cnt > IOV_MAX_) return ERR(EINVAL_);
    if (cnt != 0 && !user_range_ok(iov_u, cnt * 16)) return ERR(EFAULT_);

    for (i = 0; i < cnt; i++) {
        u64 base, len, done = 0;

        if (copy_from_user(&base, iov_u + i * 16, 8) != 0)
            return ERR(EFAULT_);
        if (copy_from_user(&len, iov_u + i * 16 + 8, 8) != 0)
            return ERR(EFAULT_);
        while (done < len) {
            u64 r = sys_read(fd, base + done, len - done);
            if ((i64)r < 0) return (total == 0) ? r : total;
            if (r == 0) break;
            total += r;
            done += r;
        }
    }
    return total;
}

/* -------------------------------------------------------------- misc simple */

static const char *task_cwd(void)
{
    Task *t = task_current();
    if (t == NULL || t->cwd[0] == 0) return "/";
    return t->cwd;
}

static int resolve_path(const char *in, char *out, u32 cap)
{
    const char *cwd;
    u32 n = 0, i = 0;
    if (in[0] == '/') {
        while (n + 1 < cap && in[n]) { out[n] = in[n]; n++; }
        out[n] = 0;
        return 0;
    }
    cwd = task_cwd();
    while (n + 1 < cap && cwd[n]) { out[n] = cwd[n]; n++; }
    if (n > 0 && out[n - 1] != '/' && n + 1 < cap) out[n++] = '/';
    while (n + 1 < cap && in[i]) { out[n++] = in[i++]; }
    out[n] = 0;
    return 0;
}

typedef struct {
    i64 f_type;
    i64 f_bsize;
    u64 f_blocks;
    u64 f_bfree;
    u64 f_bavail;
    u64 f_files;
    u64 f_ffree;
    i32 f_fsid[2];
    i64 f_namelen;
    i64 f_frsize;
    i64 f_flags;
    i64 f_spare[4];
} RudyStatfs;

static void statfs_fill(RudyStatfs *st, i64 type, u64 blocks, u64 files)
{
    memset(st, 0, sizeof(*st));
    st->f_type = type;
    st->f_bsize = 4096;
    st->f_blocks = blocks;
    st->f_bfree = 0;
    st->f_bavail = 0;
    st->f_files = files;
    st->f_ffree = 0;
    st->f_namelen = 255;
    st->f_frsize = 4096;
}

static u64 sys_statfs(u64 path_u, u64 buf_u)
{
    char path[RAMFS_MAX_NAME], res[RAMFS_MAX_NAME];
    RudyStatfs st;

    if (path_from_user(path_u, path, sizeof(path)) != 0)
        return ERR(EFAULT_);
    resolve_path(path, res, sizeof(res));
    if (!user_range_ok(buf_u, sizeof(st))) return ERR(EFAULT_);
    if (strncmp(res, "/disk", 5) == 0)
        statfs_fill(&st, 0x01021994, 256, 128);
    else if (strncmp(res, "/ext2", 5) == 0)
        statfs_fill(&st, 0xEF53, 256, 128);
    else if (strncmp(res, "/fat", 4) == 0)
        statfs_fill(&st, 0x4d44, 360, 64);
    else
        statfs_fill(&st, 0x9fa0, 0, 0);
    if (copy_to_user(buf_u, &st, sizeof(st)) != 0) return ERR(EFAULT_);
    return 0;
}

static u64 sys_fstatfs(u64 fd, u64 buf_u)
{
    Fd *f = cur_fd(fd);
    RudyStatfs st;

    if (f == NULL) return ERR(EBADF_);
    if (!user_range_ok(buf_u, sizeof(st))) return ERR(EFAULT_);
    if (f->kind == FD_RFS) statfs_fill(&st, 0x01021994, 256, 128);
    else if (f->kind == FD_EXT2) statfs_fill(&st, 0xEF53, 256, 128);
    else if (f->kind == FD_FAT) statfs_fill(&st, 0x4d44, 360, 64);
    else statfs_fill(&st, 0x9fa0, 0, 0);
    if (copy_to_user(buf_u, &st, sizeof(st)) != 0) return ERR(EFAULT_);
    return 0;
}

static u64 sys_utimensat(u64 dirfd, u64 path_u, u64 times_u, u64 flags)
{
    char path[RAMFS_MAX_NAME], res[RAMFS_MAX_NAME];
    (void)dirfd; (void)times_u; (void)flags;
    if (path_from_user(path_u, path, sizeof(path)) != 0)
        return ERR(EFAULT_);
    resolve_path(path, res, sizeof(res));
    /* No timestamp storage: accept when the path exists. */
    return path_exists_resolved(res) ? 0 : ERR(ENOENT_);
}

static u64 sys_futimens(u64 fd, u64 times_u)
{
    (void)times_u;
    return cur_fd(fd) != NULL ? 0 : ERR(EBADF_);
}

#define POLLIN_   0x001
#define POLLOUT_  0x004
#define POLLERR_  0x008
#define POLLNVAL_ 0x020

typedef struct { i32 fd; i16 events; i16 revents; } RudyPollFd;

static i16 fd_ready(Fd *f, i16 events)
{
    i16 rv = 0;

    if (f == NULL) return POLLNVAL_;
    if (f->kind == FD_SIGFD) {
        Task *pt = task_current();
        if ((events & POLLIN_) && pt != NULL && (pt->sig.pending & f->size))
            rv |= POLLIN_;
        return rv;
    }
    if (f->kind == FD_TIMER) {
        if ((events & POLLIN_) && f->idx && timer_ms() >= f->pos)
            rv |= POLLIN_;
        return rv;
    }
    if (f->kind == FD_EVENT) {
        if ((events & POLLIN_) && f->pos > 0) rv |= POLLIN_;
        if ((events & POLLOUT_) && f->pos < 0xFFFFFFFFFFFFFFF0ULL)
            rv |= POLLOUT_;
        return rv;
    }
    if (events & POLLIN_) {
        if (f->kind == FD_PIPE_R) {
            if (pipe_buffered(f->idx) > 0 || pipe_writers(f->idx) == 0)
                rv |= POLLIN_;
        } else {
            rv |= POLLIN_;
        }
    }
    if (events & POLLOUT_) {
        if (f->kind == FD_PIPE_W) {
            if (pipe_buffered(f->idx) < PIPE_BUF_SIZE) rv |= POLLOUT_;
        } else {
            rv |= POLLOUT_;
        }
    }
    return rv;
}


static u64 sys_poll(u64 fds_u, u64 nfds, u64 timeout_ms)
{
    RudyPollFd pfd;
    u64 deadline = timer_ms() + timeout_ms;
    int i, ready;

    if (nfds > 64) return ERR(EINVAL_);
    for (;;) {
        ready = 0;
        for (i = 0; i < (int)nfds; i++) {
            Fd *f;
            if (!user_range_ok(fds_u + (u64)i * sizeof(pfd), sizeof(pfd)))
                return ERR(EFAULT_);
            if (copy_from_user(&pfd, fds_u + (u64)i * sizeof(pfd), sizeof(pfd)) != 0)
                return ERR(EFAULT_);
            f = cur_fd(pfd.fd);
            pfd.revents = 0;
            pfd.revents = fd_ready(f, pfd.events);
            if (pfd.revents != 0) ready++;
            if (copy_to_user(fds_u + (u64)i * sizeof(pfd), &pfd, sizeof(pfd)) != 0)
                return ERR(EFAULT_);
        }
        if (ready > 0 || timeout_ms == 0) return (u64)ready;
        if ((i64)(timer_ms() - deadline) >= 0) return 0;
        timer_sleep_ms(1);
    }
}

static u64 sys_select(u64 nfds, u64 r_u, u64 w_u, u64 e_u, u64 tv_u)
{
    u64 rset = 0, wset = 0, rout = 0, wout = 0;
    u64 deadline = timer_ms();
    int i, ready;

    (void)e_u;
    if (nfds > 64) nfds = 64;
    if (r_u != 0 && copy_from_user(&rset, r_u, 8) != 0) return ERR(EFAULT_);
    if (w_u != 0 && copy_from_user(&wset, w_u, 8) != 0) return ERR(EFAULT_);
    if (tv_u != 0) {
        u64 tv[2];                       /* {sec, usec} */
        if (copy_from_user(tv, tv_u, sizeof(tv)) != 0) return ERR(EFAULT_);
        deadline += tv[0] * 1000ULL + tv[1] / 1000ULL;
    }
    for (;;) {
        ready = 0;
        rout = 0;
        wout = 0;
        for (i = 0; i < (int)nfds; i++) {
            Fd *f = cur_fd(i);
            if (rset & (1ULL << i)) {
                if (fd_ready(f, POLLIN_) & POLLIN_) { rout |= (1ULL << i); ready++; }
            }
            if (wset & (1ULL << i)) {
                if (fd_ready(f, POLLOUT_) & POLLOUT_) { wout |= (1ULL << i); ready++; }
            }
        }
        if (ready > 0 || timer_ms() >= deadline) break;
        timer_sleep_ms(1);
    }
    if (r_u != 0 && copy_to_user(r_u, &rout, 8) != 0) return ERR(EFAULT_);
    if (w_u != 0 && copy_to_user(w_u, &wout, 8) != 0) return ERR(EFAULT_);
    return (u64)ready;
}

static u64 sys_eventfd2(u64 initval, u64 flags)
{
    int slot;

    if (flags & ~0x80000u)                   /* only EFD_CLOEXEC accepted */
        return ERR(EINVAL_);
    slot = fd_slot_alloc(3);
    if (slot < 0) return ERR(EMFILE_);
    task_current()->fds[slot].kind = FD_EVENT;
    task_current()->fds[slot].idx = 0;
    task_current()->fds[slot].pos = initval;
    task_current()->fds[slot].size = 0;
    task_current()->fds[slot].path[0] = 0;
    return (u64)slot;
}

typedef struct {
    i64 uptime;
    u64 loads[3];
    u64 totalram;
    u64 freeram;
    u64 sharedram;
    u64 bufferram;
    u64 totalswap;
    u64 freeswap;
    u16 procs;
    u16 pad;
    u64 totalhigh;
    u64 freehigh;
    u32 mem_unit;
    char _f[20 - 2 * sizeof(u64) - sizeof(u32)];
} RudySysinfo;

static u64 sys_signalfd4(u64 fd, u64 mask_u, u64 sizemask, u64 flags)
{
    u64 mask = 0;
    int slot;

    (void)fd; (void)flags;
    if (sizemask < 8) return ERR(EINVAL_);
    if (copy_from_user(&mask, mask_u, 8) != 0) return ERR(EFAULT_);
    slot = fd_slot_alloc(3);
    if (slot < 0) return ERR(EMFILE_);
    task_current()->fds[slot].kind = FD_SIGFD;
    task_current()->fds[slot].idx = 0;
    task_current()->fds[slot].pos = 0;
    task_current()->fds[slot].size = mask;
    task_current()->fds[slot].path[0] = 0;
    return (u64)slot;
}

static u64 sys_timerfd_create(u64 clockid, u64 flags)
{
    int slot;
    (void)clockid;                       /* MONOTONIC only */
    if (flags & ~0x80000u) return ERR(EINVAL_);
    slot = fd_slot_alloc(3);
    if (slot < 0) return ERR(EMFILE_);
    task_current()->fds[slot].kind = FD_TIMER;
    task_current()->fds[slot].idx = 0;
    task_current()->fds[slot].pos = 0;
    task_current()->fds[slot].size = 0;
    task_current()->fds[slot].path[0] = 0;
    return (u64)slot;
}

static u64 sys_timerfd_settime(u64 fd, u64 flags, u64 new_u, u64 old_u)
{
    Fd *f = cur_fd(fd);
    u64 spec[4];                         /* {sec, nsec, isec, insec} */
    u64 interval_ms, value_ms;

    (void)flags;
    if (f == NULL || f->kind != FD_TIMER) return ERR(EBADF_);
    if (copy_from_user(spec, new_u, sizeof(spec)) != 0) return ERR(EFAULT_);
    (void)old_u;
    interval_ms = spec[2] * 1000ULL + spec[3] / 1000000ULL;
    value_ms = spec[0] * 1000ULL + spec[1] / 1000000ULL;
    if (value_ms == 0) {
        f->idx = 0;
        return 0;
    }
    f->pos = timer_ms() + value_ms;
    f->size = interval_ms;
    f->idx = 1;
    return 0;
}

static u64 sys_timerfd_gettime(u64 fd, u64 cur_u)
{
    Fd *f = cur_fd(fd);
    u64 spec[2];
    i64 left;

    if (f == NULL || f->kind != FD_TIMER) return ERR(EBADF_);
    left = f->idx ? (i64)(f->pos - timer_ms()) : 0;
    if (left < 0) left = 0;
    spec[0] = (u64)left / 1000;
    spec[1] = ((u64)left % 1000) * 1000000ULL;
    if (copy_to_user(cur_u, spec, sizeof(spec)) != 0) return ERR(EFAULT_);
    return 0;
}

static u64 sys_sysinfo(u64 buf_u)
{
    RudySysinfo si;
    Task *t;
    int i, procs = 0;

    memset(&si, 0, sizeof(si));
    si.uptime = (i64)(timer_ms() / 1000);
    si.totalram = mem_usable_bytes();
    si.freeram = 0;
    for (i = 0; i < MAX_TASKS; i++) {
        Task *tt = task_at(i);
        if (tt != NULL && tt->state != TASK_FREE) procs++;
    }
    t = task_current();
    (void)t;
    si.procs = (u16)procs;
    si.mem_unit = 1;
    if (!user_range_ok(buf_u, sizeof(si))) return ERR(EFAULT_);
    if (copy_to_user(buf_u, &si, sizeof(si)) != 0) return ERR(EFAULT_);
    return 0;
}

static u64 sys_getgroups(u64 size, u64 list_u)
{
    (void)list_u;
    (void)size;                    /* no supplementary groups: count is 0 */
    return 0;
}

static u64 sys_getcwd(u64 buf_u, u64 size)
{
    const char *cwd = task_cwd();
    u32 len = (u32)strlen(cwd) + 1;

    if (buf_u == 0) return ERR(EFAULT_);
    if (size < len) return ERR(ERANGE_);
    if (!user_range_ok(buf_u, len)) return ERR(EFAULT_);
    if (copy_to_user(buf_u, cwd, len) != 0) return ERR(EFAULT_);
    return len;
}

static u64 sys_chdir(u64 path_u)
{
    char path[RAMFS_MAX_NAME], res[RAMFS_MAX_NAME];
    Task *t = task_current();

    if (path_from_user(path_u, path, sizeof(path)) != 0)
        return ERR(EFAULT_);
    if (t == NULL) return ERR(EPERM_);
    resolve_path(path, res, sizeof(res));
    if (dir_kind_of(res) == 0) return ERR(ENOENT_);
    {
        u32 i = 0;
        while (i + 1 < sizeof(t->cwd) && res[i]) { t->cwd[i] = res[i]; i++; }
        t->cwd[i] = 0;
    }
    return 0;
}

static u64 sys_ioctl(u64 fd, u64 req, u64 arg)
{
    (void)fd;
    (void)req;
    (void)arg;
    /* No terminal driver: TCGETS and friends are "not a tty". */
    return ERR(ENOTTY_);
}

static u64 sys_getrlimit(u64 res, u64 rl_u)
{
    u64 cur, max;

    if (!user_range_ok(rl_u, 16)) return ERR(EFAULT_);
    if (res == 7) {                     /* RLIMIT_NOFILE */
        cur = 1024; max = 1024;
    } else if (res == 3) {              /* RLIMIT_STACK */
        cur = 8u * 1024u * 1024u; max = ~0ULL;
    } else {
        cur = ~0ULL; max = ~0ULL;
    }
    if (user_write_u64(rl_u, cur) != 0) return ERR(EFAULT_);
    if (user_write_u64(rl_u + 8, max) != 0) return ERR(EFAULT_);
    return 0;
}

static u64 sys_prlimit64(u64 pid, u64 res, u64 newp, u64 oldp)
{
    (void)pid;
    /* RudyOS has no resource accounting and cannot lower limits. */
    if (newp != 0) return ERR(EINVAL_);
    if (oldp != 0) return sys_getrlimit(res, oldp);
    return 0;
}

static u64 sys_nanosleep(u64 req_u, u64 rem_u)
{
    u64 sec, nsec, ms;

    if (req_u == 0 || !user_range_ok(req_u, 16)) return ERR(EFAULT_);
    if (copy_from_user(&sec, req_u, 8) != 0) return ERR(EFAULT_);
    if (copy_from_user(&nsec, req_u + 8, 8) != 0) return ERR(EFAULT_);
    if (nsec > 999999999ULL) return ERR(EINVAL_);

    if (sec > 1000000ULL) ms = 1000000ULL * 1000ULL;   /* -O2 may fold */
    else ms = sec * 1000ULL + nsec / 1000000ULL;
    if (ms > 1000ULL) ms = 1000ULL;                   /* bounded to 1 s */
    if (ms != 0) {
        /* The syscall gates enter with IF cleared; timer_sleep_ms() waits on
         * the PIT interrupt, so interrupts must be enabled for the nap. */
        __asm__ volatile("sti");
        timer_sleep_ms(ms);
        __asm__ volatile("cli");
    }
    if (rem_u != 0) {
        if (user_zero(rem_u, 16) != 0) return ERR(EFAULT_);
    }
    return 0;
}

/* ------------------------------------------------------------- unknown log */

#define UNKNOWN_LOG_SLOTS 8

static u32 g_unknown_nr[UNKNOWN_LOG_SLOTS];
static int g_unknown_count;

static void log_unknown(u32 nr)
{
    int i;

    for (i = 0; i < g_unknown_count; i++) {
        if (g_unknown_nr[i] == nr) return;
    }
    if (g_unknown_count >= UNKNOWN_LOG_SLOTS) return;   /* table full: silent */
    g_unknown_nr[g_unknown_count++] = nr;
    kprintf("[user] unknown syscall %d\n", (int)nr);
}

/* readlink(): busybox resolves its own executable through /proc/self/exe before
 * re-exec'ing an applet, so report the disk path we launched it from. */
static int fd_link_target(Fd *f, char *buf, u32 cap)
{
    switch (f->kind) {
    case FD_FREE:   return -1;
    case FD_STDIO:  return ksnprintf(buf, cap, "/dev/console");
    case FD_PIPE_R: return ksnprintf(buf, cap, "pipe:[%d]r", f->idx);
    case FD_PIPE_W: return ksnprintf(buf, cap, "pipe:[%d]w", f->idx);
    case FD_RFS:    return ksnprintf(buf, cap, "/disk/%s", f->path);
    case FD_EXT2:   return ksnprintf(buf, cap, "/ext2/%s", f->path);
    case FD_FAT:    return ksnprintf(buf, cap, "/fat/%s", f->path);
    case FD_RAMFS:  return ksnprintf(buf, cap, "/ramfs/%s", f->path);
    case FD_PROC:   return ksnprintf(buf, cap, "/proc");
    case FD_SOCK:   return ksnprintf(buf, cap, "socket:[%d]", f->idx);
    case FD_EVENT:  return ksnprintf(buf, cap, "anon:[eventfd]");
    case FD_TIMER:  return ksnprintf(buf, cap, "anon:[timerfd]");
    case FD_SIGFD:  return ksnprintf(buf, cap, "anon:[signalfd]");
    case FD_DEV:    return ksnprintf(buf, cap, "%s",
                         f->idx == 0 ? "/dev/null" :
                         (f->idx == 1 ? "/dev/zero" :
                          (f->idx == 2 ? "/dev/tty" : "/dev/urandom")));
    default:        return ksnprintf(buf, cap, "anon:[%d]", f->idx);
    }
}

static u64 sys_readlink(u64 path_u, u64 buf_u, u64 bufsize)
{
    char path[RAMFS_MAX_NAME], res[RAMFS_MAX_NAME], target[64];
    const char *q;
    int pid, n, len;
    u64 out;

    if (path_from_user(path_u, path, sizeof(path)) != 0) return ERR(EFAULT_);
    resolve_path(path, res, sizeof(res));

    if (strncmp(res, "/proc/", 6) == 0) {
        q = res + 6;
        if (strncmp(q, "self/", 5) == 0) {
            pid = task_current() ? task_current()->pid : 1;
            q += 5;
        } else {
            pid = parse_pid(q);
            while (*q >= '0' && *q <= '9') q++;
            if (*q == '/') q++;
        }
        if (strncmp(q, "fd/", 3) == 0) {
            Task *pt = task_get(pid);
            n = parse_pid(q + 3);
            if (pt == NULL || n < 0 || n >= TASK_MAX_FDS) return ERR(ENOENT_);
            len = fd_link_target(&pt->fds[n], target, sizeof(target));
            if (len < 0) return ERR(ENOENT_);
            out = (u64)len;
            if (out > bufsize) out = bufsize;
            if (!user_range_ok(buf_u, out)) return ERR(EFAULT_);
            if (out > 0 && copy_to_user(buf_u, target, out) != 0)
                return ERR(EFAULT_);
            return out;
        }
        if (strcmp(res, "/proc/self/exe") == 0) {
            const char *exe = "/bin/busybox";
            len = (int)strlen(exe);
            out = (u64)len;
            if (out > bufsize) out = bufsize;
            if (out > 0 && copy_to_user(buf_u, exe, out) != 0) return ERR(EFAULT_);
            return out;
        }
    }
    return ERR(ENOENT_);
}
/* ------------------------------------------------------- process creation */

/* fork/vfork/clone/execve/wait4. fork copies the address space; clone with
 * CLONE_VM (or vfork) shares it and the caller blocks until the child execs or
 * exits; execve replaces the current image and the syscall return path lands in
 * the new program; wait4 reaps a zombie child. */
static u64 sys_fork(Regs *r, int share_vm, u64 child_stack)
{
    Task *t = task_current();
    int pid;

    if (t == NULL || !t->is_user) return ERR(EINVAL_);

    pid = proc_fork(r->rip, r->rsp, share_vm, child_stack);
    if (pid < 0) return ERR(ENOMEM_);
    if (share_vm) task_block(WAIT_CHILD, pid);
    return (u64)pid;
}

static u64 sys_clone(u64 flags, u64 child_stack, u64 ptid, u64 ctid, u64 tls)
{
    (void)ptid; (void)ctid; (void)tls;
    if (flags & 0x00010000ULL) return ERR(EINVAL_);   /* CLONE_THREAD unsupported */
    if (g_current_regs == NULL) return ERR(EINVAL_);
    return sys_fork(g_current_regs, (flags & 0x00000100ULL) ? 1 : 0, child_stack);
}

static u64 sys_execve(u64 path_u, u64 argv_u, u64 envp_u)
{
    char path[RAMFS_MAX_NAME];
    static char argbuf[16][64];
    const char *av[16];
    u64 entry = 0, rsp = 0;
    int argc = 0, i, rc;

    (void)envp_u;
    if (path_from_user(path_u, path, sizeof(path)) != 0) return ERR(EFAULT_);
    if (applet_alias_path(path)) {
        const u8 *d = NULL;
        u32 dlen = 0;
        if (ramfs_lookup(path, &d, &dlen) != 0) {
            strncpy(path, "/bin/busybox", sizeof(path) - 1);
            path[sizeof(path) - 1] = 0;
        }
    }
    if (argv_u != 0) {
        for (i = 0; i < 16; i++) {
            u64 p = 0;
            if (copy_from_user(&p, argv_u + (u64)i * 8, 8) != 0) return ERR(EFAULT_);
            if (p == 0) break;
            {
                char c;
                int n = 0;
                while (n < 63) {
                    if (copy_from_user(&c, p + (u64)n, 1) != 0) return ERR(EFAULT_);
                    argbuf[i][n++] = c;
                    if (c == 0) break;
                }
                argbuf[i][63] = 0;
            }
            av[i] = argbuf[i];
            argc = i + 1;
        }
    }
    if (argc == 0) { av[0] = path; argc = 1; }
    rc = proc_execve_current(path, av, argc, &entry, &rsp);
    if (rc != 0) return ERR(ENOENT_);
    if (g_current_regs != NULL) {
        g_current_regs->rip = entry;
        g_current_regs->rsp = rsp;
        g_current_regs->rax = 0;
        g_current_regs->cs = 0x1B;
        g_current_regs->ss = 0x23;
        g_current_regs->rflags = 0x202;
    }
    return 0;
}

static u64 sys_wait4(u64 pid, u64 status_u, u64 options, u64 rusage)
{
    Task *me = task_current();
    int target = (pid == (u64)-1) ? -1 : (int)pid;
    int wno = (int)(options & 1u);
    (void)rusage;

    if (me == NULL || !me->is_user) return ERR(ECHILD_);
    for (;;) {
        Task *z = task_child_zombie(me->pid, target);
        if (z != NULL) {
            u32 st = (u32)(((u32)z->exit_code & 0xFFu) << 8);
            int zpid = z->pid;
            if (status_u != 0 && copy_to_user(status_u, &st, 4) != 0)
                return ERR(EFAULT_);
            task_reap(z);
            return (u64)zpid;
        }
        if (!task_child_exists(me->pid, target)) return ERR(ECHILD_);
        if (wno) return 0;
        task_block(WAIT_CHILD, target);
    }
}

/* --------------------------------------------------------------- dispatch */


/* --------------------------------------------------------- VFS-lite (v0.3)
 *
 * The ramfs is a flat file table.  To let `busybox ls /` work we expose a tiny
 * synthesised directory tree built from that table:
 *
 *   /            -> "apps", "bin"
 *   /apps, /bin  -> the files whose ramfs path starts with that prefix
 *
 * One directory descriptor (DIR_FD) carries the read cursor; a single directory
 * can be open at a time, which is enough for ls.
 */
#define DIR_FD 19

static u64 g_dir_pos;
static int g_dir_kind;              /* 0 none, 1 root, 2 /apps, 3 /bin */

static int has_slash(const char *s2)
{
    while (*s2) {
        if (*s2 == '/') return 1;
        s2++;
    }
    return 0;
}

static int dir_kind_of(const char *path)
{
    if (path[0] == '/' && path[1] == 0) return 1;
    if (!strcmp(path, "/apps")) return 2;
    if (!strcmp(path, "/bin")) return 3;
    if (!strcmp(path, "/disk")) return 4;
    if (!strcmp(path, "/ext2")) return 5;
    if (!strcmp(path, "/fat")) return 6;
    if (!strcmp(path, "/proc")) return 7;
    if (!strcmp(path, "/dev")) return 11;
    if (strncmp(path, "/proc/", 6) == 0 && is_digits(path + 6)) return 8;
    if (strncmp(path, "/proc/", 6) == 0 && path[6] >= '0' && path[6] <= '9') {
        const char *q = path + 6;
        while (*q >= '0' && *q <= '9') q++;
        if (q > path + 6 && q[0] == '/') {
            if (q[1] == 'f' && q[2] == 'd' && q[3] == 0) return 9;
            if (!strcmp(q, "/fdinfo")) return 10;
        }
    }
    return 0;
}

static int g_dir_pid;
static int g_proc_pid_count;

static const char *dir_prefix(int kind)
{
    return (kind == 2) ? "/apps/" : (kind == 3) ? "/bin/" : "/";
}

/* Fill out[] with "." , ".." and the real entries; returns the count. */
static int dir_entries(int kind, const char **out, int max)
{
    int n = 0, i;
    if (max < 2) return 0;
    out[n++] = ".";
    out[n++] = "..";
    if (kind == 1) {
        if (n < max) out[n++] = "apps";
        if (n < max) out[n++] = "bin";
        return n;
    }
    if (kind == 11) {
        if (n < max) out[n++] = "null";
        if (n < max) out[n++] = "zero";
        if (n < max) out[n++] = "tty";
        if (n < max) out[n++] = "random";
        if (n < max) out[n++] = "urandom";
        return n;
    }
    if (kind == 9 || kind == 10) {
        /* /proc/<pid>/fd: one entry per open descriptor. */
        static char fd_names[TASK_MAX_FDS][4];
        Task *pt = task_get(g_dir_pid);
        int fi;
        if (pt != NULL) {
            for (fi = 0; fi < TASK_MAX_FDS && n < max; fi++) {
                if (pt->fds[fi].kind == FD_FREE) continue;
                ksnprintf(fd_names[fi], sizeof(fd_names[fi]), "%d", fi);
                out[n++] = fd_names[fi];
            }
        }
        return n;
    }
    if (kind == 8) {
        /* /proc/<pid>: one file set. */
        if (n < max) out[n++] = "stat";
        if (n < max) out[n++] = "status";
        if (n < max) out[n++] = "cmdline";
        if (n < max) out[n++] = "maps";
        if (n < max) out[n++] = "comm";
        return n;
    }
    if (kind == 11) return 2;              /* DT_CHR */
    if (kind == 9) return 10;              /* DT_LNK */
    if (kind == 10) return 8;              /* DT_REG */
    if (kind == 7) {
        /* Virtual /proc: the files above, self/, mounts and live pids. */
        g_proc_pid_count = 0;
        {
            int ti;
            static char pid_names[16][8];
            int pn = 0;
            for (ti = 0; ti < MAX_TASKS && n < max && pn < 16; ti++) {
                Task *tt = task_at(ti);
                if (tt == NULL || tt->state == TASK_FREE) continue;
                ksnprintf(pid_names[pn], sizeof(pid_names[pn]), "%d", tt->pid);
                out[n++] = pid_names[pn++];
                g_proc_pid_count++;
            }
        }
        if (n < max) out[n++] = "cpuinfo";
        if (n < max) out[n++] = "meminfo";
        if (n < max) out[n++] = "version";
        if (n < max) out[n++] = "uptime";
        if (n < max) out[n++] = "self";
        if (n < max) out[n++] = "mounts";
        if (n < max) out[n++] = "loadavg";
        if (n < max) out[n++] = "stat";
        return n;
    }
    if (kind == 6) {
        /* Read-only FAT12 mounted at /fat (upper-case 8.3 names). */
        static char fat_names[24][64];
        u32 fsz;
        while (n - 2 < 24 && n < max &&
               fat_readdir((u32)(n - 2), fat_names[n - 2], 64, &fsz) == 0) {
            out[n] = fat_names[n - 2];
            n++;
        }
        return n;
    }
    if (kind == 5) {
        /* Read-only ext2 mounted at /ext2; index 0/1 are "." and "..". */
        static char ext2_names[24][64];
        u32 ino;
        while (n - 2 < 24 && n < max &&
               ext2_vfs_readdir(2, (u32)(n - 2), ext2_names[n - 2], 64, &ino) == 0) {
            out[n] = ext2_names[n - 2];
            n++;
        }
        return n;
    }
    if (kind == 4) {
        /* Writable RFS volume: names come from the on-disk directory table. */
        static char rfs_names[24][RFS_NAME_LEN];
        u32 sz;
        while (n - 2 < 24 && n < max && rfs_readdir((u32)(n - 2), rfs_names[n - 2], RFS_NAME_LEN, &sz) == 0) {
            out[n] = rfs_names[n - 2];
            n++;
        }
        return n;
    }
    for (i = 0; i < ramfs_count() && n < max; i++) {
        const char *nm = ramfs_name(i);
        const char *pre = dir_prefix(kind);
        usize pl = strlen(pre);
        if (strncmp(nm, pre, pl) == 0 && nm[pl] != 0 && !has_slash(nm + pl))
            out[n++] = nm + pl;
    }
    return n;
}

static int dir_entry_type(int kind, int idx)
{
    if (idx < 2) return 4;          /* DT_DIR */
    if (kind == 1) return 4;
    if (kind == 7) {
        if (idx - 2 < g_proc_pid_count) return 4;   /* /proc/<pid> */
        if (idx == 6) return 4;                     /* /proc/self */
    }
    return 8;                       /* DT_REG */
}

/* Copy a NUL-terminated user path into out; returns 0 or -1. */
static int path_from_user(u64 ptr, char *out, u64 outsz)
{
    u64 len = 0;
    if (!user_range_ok(ptr, 1)) return -1;
    while (len < outsz - 1) {
        char ch;
        if (copy_from_user(&ch, ptr + len, 1) != 0) return -1;
        out[len++] = ch;
        if (ch == 0) return 0;
    }
    out[outsz - 1] = 0;
    return 0;
}

/* x86-64 struct stat (144 bytes): st_nlink@16, st_mode@24, st_size@48,
 * st_blksize@56. */
static int fill_stat(u8 *st, u32 mode, i64 size)
{
    i64 blk = 4096;
    u64 nlink = 1;
    memset(st, 0, 144);
    memcpy(st + 16, &nlink, 8);
    memcpy(st + 24, &mode, 4);
    memcpy(st + 48, &size, 8);
    memcpy(st + 56, &blk, 8);
    return 0;
}

static u64 dir_open(const char *path)
{
    int k = dir_kind_of(path);
    if (k == 0) return (u64)-1;
    g_dir_kind = k;
    g_dir_pos = 0;
    g_dir_pid = (k == 8 || k == 9 || k == 10) ? parse_pid(path + 6) : 0;
    return DIR_FD;
}

/* "/bin/<name>" for a name that is not a real ramfs file: RudyOS maps those to
 * the single static busybox binary so ash's PATH search finds applets
 * (`cat`, `uname`, ...) exactly like a normal Linux rootfs. */
static int applet_alias_path(const char *path)
{
    const char *name;
    const char *p;

    if (strncmp(path, "/bin/", 5) != 0) return 0;
    name = path + 5;
    if (*name == 0) return 0;
    for (p = name; *p; p++) {
        if (*p == '/') return 0;
    }
    return 1;
}

/* stat/lstat by a kernel string path. */
static u64 stat_path_kernel(const char *path, u64 st_ptr)
{
    u8 st[144];
    int kind;
    const u8 *data;
    u32 len;
    char selfbuf[RAMFS_MAX_NAME];

    if (strncmp(path, "/proc/self/", 11) == 0 && task_current() != NULL &&
        strcmp(path, "/proc/self/fd") != 0) {
        ksnprintf(selfbuf, sizeof(selfbuf), "/proc/%d/%s",
                  task_current()->pid, path + 11);
        path = selfbuf;
    }
    kind = dir_kind_of(path);
    if (kind != 0) {
        fill_stat(st, 0x41EDu, 0);          /* S_IFDIR | 0755 */
        if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
        return 0;
    }
    if (strcmp(path, "/dev/null") == 0 || strcmp(path, "/dev/zero") == 0 ||
        strcmp(path, "/dev/tty") == 0 || strcmp(path, "/dev/random") == 0 ||
        strcmp(path, "/dev/urandom") == 0) {
        fill_stat(st, 0x21B6u, 0);        /* char device 0666 */
        if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
        return 0;
    }
    if (strncmp(path, "/proc/", 6) == 0 && path[6] >= '0' && path[6] <= '9') {
        const char *q = path + 6;
        int pid = parse_pid(q), file = -1, size = 0;
        char pbuf[512];
        while (*q >= '0' && *q <= '9') q++;
        if (*q == 0) {
            fill_stat(st, 0x41EDu, 0);      /* /proc/<pid> directory */
            if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
            return 0;
        }
        if (*q == '/') {
            q++;
            if (!strcmp(q, "status")) file = 0;
            else if (!strcmp(q, "stat")) file = 1;
            else if (!strcmp(q, "cmdline")) file = 2;
            else if (!strcmp(q, "maps")) file = 3;
            else if (!strcmp(q, "comm")) file = 4;
        }
        if (file < 0) {
            if (!strcmp(q, "fd")) {
                fill_stat(st, 0x41EDu, 0);
                if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
                return 0;
            }
            if (!strcmp(q, "fdinfo")) {
                fill_stat(st, 0x41EDu, 0);
                if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
                return 0;
            }
            if (strncmp(q, "fdinfo/", 7) == 0) {
                Task *pt = task_get(pid);
                char ibuf[128];
                int n = parse_pid(q + 7);
                int il;
                if (pt == NULL || n < 0 || n >= TASK_MAX_FDS ||
                    pt->fds[n].kind == FD_FREE)
                    return ERR(ENOENT_);
                il = proc_render(PPID_FDINFO_MAGIC | (pid << 5) | n,
                                 ibuf, sizeof(ibuf));
                fill_stat(st, 0x81A4u, (i64)il);
                if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
                return 0;
            }
            if (strncmp(q, "fd/", 3) == 0) {
                Task *pt = task_get(pid);
                char tbuf[64];
                int n = parse_pid(q + 3);
                int tl;
                if (pt == NULL || n < 0 || n >= TASK_MAX_FDS) return ERR(ENOENT_);
                tl = fd_link_target(&pt->fds[n], tbuf, sizeof(tbuf));
                if (tl < 0) return ERR(ENOENT_);
                fill_stat(st, 0xA1FFu, (i64)tl);   /* symlink, 0777 */
                if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
                return 0;
            }
            return ERR(ENOENT_);
        }
        if (task_get(pid) == NULL) return ERR(ENOENT_);
        size = proc_render(PPID_FD_MAGIC | (pid << 3) | file, pbuf, sizeof(pbuf));
        fill_stat(st, 0x81A4u, (i64)size);
        if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
        return 0;
    }
    if (strncmp(path, "/proc/", 6) == 0) {
        int pidx;
        if (strcmp(path + 6, "self") == 0) {
            fill_stat(st, 0x41EDu, 0);
            if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
            return 0;
        }
        pidx = proc_lookup(path + 6);
        if (pidx < 0) return ERR(ENOENT_);
        {
            char pbuf[512];
            int pn = proc_render(pidx, pbuf, sizeof(pbuf));
            fill_stat(st, 0x81A4u, (i64)pn);
            if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
            return 0;
        }
    }
    if (ramfs_lookup(path, &data, &len) == 0) {
        fill_stat(st, 0x81A4u, (i64)len);   /* S_IFREG | 0644 */
        if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
        return 0;
    }
    if (strncmp(path, "/disk/", 6) == 0) {
        u32 ridx;

        if (rfs_lookup(path + 6, &ridx) == 0) {
            fill_stat(st, 0x81A4u, (i64)rfs_size(ridx));
            if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
            return 0;
        }
        return ERR(ENOENT_);
    }
    if (strncmp(path, "/fat/", 5) == 0) {
        u32 fcluster, fsize;
        if (fat_ready() && fat_lookup(path + 5, &fcluster, &fsize) == 0) {
            fill_stat(st, 0x81A4u, (i64)fsize);
            if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
            return 0;
        }
        return ERR(ENOENT_);
    }
    if (strncmp(path, "/ext2/", 6) == 0) {
        u32 einode;
        if (ext2_vfs_ready() && ext2_vfs_lookup(path + 5, &einode) == 0) {
            fill_stat(st, 0x81A4u, (i64)ext2_vfs_size(einode));
            if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
            return 0;
        }
        return ERR(ENOENT_);
    }
    if (applet_alias_path(path) &&
        ramfs_lookup("/bin/busybox", &data, &len) == 0) {
        fill_stat(st, 0x81EDu, (i64)len);   /* S_IFREG | 0755, executable */
        if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
        return 0;
    }
    return ERR(ENOENT_);
}

/* user-pointer wrapper for stat(4)/lstat(6) */
static u64 sys_stat_path(u64 path_ptr, u64 st_ptr)
{
    char path[RAMFS_MAX_NAME];
    if (path_from_user(path_ptr, path, sizeof(path)) != 0) return ERR(EFAULT_);
    return stat_path_kernel(path, st_ptr);
}

static u64 sys_fstat_dir(u64 st_ptr)
{
    u8 st[144];
    fill_stat(st, 0x41EDu, 0);
    if (copy_to_user(st_ptr, st, 144) != 0) return ERR(EFAULT_);
    return 0;
}

/* sendfile(out, in, offset, count): busybox uses it to copy a file to stdout.
 * Implemented as a bounded read/write loop over the descriptor table, which
 * works for ramfs, ext2 and RFS files alike. The offset pointer is ignored
 * (callers may pass NULL) because the read position lives in the fd. */
static u64 sys_sendfile(u64 out_fd, u64 in_fd, u64 offset_ptr, u64 count)
{
    u8 buf[512];
    u64 total = 0;
    (void)offset_ptr;
    while (total < count) {
        u64 want = count - total;
        int r, w;
        if (want > sizeof(buf)) want = sizeof(buf);
        r = (int)sys_read(in_fd, (u64)(usize)buf, want);
        if (r < 0) return total > 0 ? total : (u64)r;
        if (r == 0) break;
        w = (int)sys_write(out_fd, (u64)(usize)buf, (u64)r);
        if (w < 0) return total > 0 ? total : (u64)w;
        total += (u64)w;
        if ((u64)w < (u64)r) break;
    }
    return total;
}

static u64 sys_getdents64(u64 fd, u64 buf, u64 count)
{
    static const char *names[RAMFS_MAX_FILES + 4];
    int n, i;
    u64 written = 0;

    if (fd != DIR_FD || g_dir_kind == 0) return ERR(EBADF_);
    n = dir_entries(g_dir_kind, names, (int)(sizeof(names) / sizeof(names[0])));

    for (i = (int)g_dir_pos; i < n; i++) {
        usize nl = strlen(names[i]) + 1;
        u64 reclen = (19 + nl + 7) & ~7ULL;
        u8 ent[16 + 264];
        u64 ino = (u64)i + 1;
        i64 off = (i64)(i + 1);
        u16 rl = (u16)reclen;
        u8 type = (u8)dir_entry_type(g_dir_kind, i);

        if (written + reclen > count) break;
        memset(ent, 0, sizeof(ent));
        memcpy(ent + 0, &ino, 8);
        memcpy(ent + 8, &off, 8);
        memcpy(ent + 16, &rl, 2);
        ent[18] = type;
        memcpy(ent + 19, names[i], nl);
        if (copy_to_user(buf + written, ent, reclen) != 0) return ERR(EFAULT_);

        written += reclen;
        g_dir_pos = (u64)(i + 1);
    }
    return written;
}

void syscall_dispatch(Regs *r)
{
    u64 n = r->rax;
    g_current_regs = r;
    u64 a1 = r->rdi, a2 = r->rsi, a3 = r->rdx;
    u64 a4 = r->r10, a5 = r->r8, a6 = r->r9;

    g_syscalls++;


    switch (n) {
    /* ---- original RudyOS v0.2 set ---- */
    case SYS_WRITE:
        r->rax = sys_write(a1, a2, a3);
        break;
    case SYS_READ:
        r->rax = sys_read(a1, a2, a3);
        break;
    case SYS_OPEN: {
        char dpath[RAMFS_MAX_NAME];
        if (path_from_user(a1, dpath, sizeof(dpath)) == 0) {
            u64 dfd = dir_open(dpath);
            if (dfd != (u64)-1) { r->rax = dfd; break; }
        }
        r->rax = sys_open(a1, a2);
        break;
    }
    case SYS_CLOSE:
        if (a1 == DIR_FD) { g_dir_kind = 0; r->rax = 0; break; }
        r->rax = sys_close(a1);
        break;
    case SYS_GETPID:
        r->rax = task_current() != NULL ? (u64)task_current()->pid : 1;
        break;
    case SYS_EXIT:
    case SYS_EXIT_GROUP:
        g_user_exit_code = a1 & 0xFF;
        /* v0.4: turn the current task into a zombie; the parent blocked in
         * proc_wait() is woken and reaps it. Never returns. */
        proc_exit_current((int)(a1 & 0xFF));
        break;

    /* ---- v0.4 process model ---- */
    case SYS_FORK:
        r->rax = sys_fork(r, 0, 0);
        break;
    case SYS_VFORK:
        r->rax = sys_fork(r, 1, 0);
        break;
    case SYS_CLONE:
        r->rax = sys_clone(a1, a2, a3, a4, a5);
        break;
    case SYS_EXECVE:
        r->rax = sys_execve(a1, a2, a3);
        break;
    case SYS_WAIT4:
        r->rax = sys_wait4(a1, a2, a3, a4);
        break;
    case SYS_DUP:
        r->rax = sys_dup(a1);
        break;
    case SYS_DUP2:
        r->rax = sys_dup2(a1, a2);
        break;
    case SYS_PIPE:
        r->rax = sys_pipe2(a1, 0);
        break;
    case SYS_PIPE2:
        r->rax = sys_pipe2(a1, a2);
        break;
    case SYS_SOCKETPAIR:
        r->rax = sys_socketpair(a1, a2, a3, a4);
        break;
    case SYS_FUTEX:
        r->rax = sys_futex(a1, a2, a3, a4, a5, a6);
        break;
    case SYS_SOCKET:
        r->rax = sys_socket(a1, a2, a3);
        break;
    case SYS_BIND:
        r->rax = sys_bind(a1, a2, a3);
        break;
    case SYS_LISTEN:
        r->rax = sys_listen(a1, a2);
        break;
    case SYS_CONNECT:
        r->rax = sys_connect(a1, a2, a3);
        break;
    case SYS_ACCEPT:
        r->rax = sys_accept(a1, a2, a3);
        break;
    case SYS_GETSOCKNAME:
        r->rax = sys_getsockname(a1, a2, a3);
        break;
    case SYS_GETPEERNAME:
        r->rax = sys_getpeername(a1, a2, a3);
        break;
    case SYS_RENAME:
        r->rax = sys_rename(a1, a2);
        break;
    case SYS_RENAMEAT:
        r->rax = sys_renameat(a1, a2, a3, a4);
        break;
    case SYS_CHOWN:
    case SYS_LCHOWN:
        r->rax = sys_chown(a1, a2, a3);
        break;
    case SYS_FCHOWN:
        r->rax = sys_fchown(a1, a2, a3);
        break;
    case SYS_FCHOWNAT:
        r->rax = sys_chown(a2, a3, a4);
        break;
    case SYS_CHMOD:
        r->rax = sys_chmod(a1, a2);
        break;
    case SYS_FCHMOD:
        r->rax = sys_fchmod(a1, a2);
        break;
    case SYS_FCHMODAT:
        r->rax = sys_fchmodat(a1, a2, a3);
        break;
    case SYS_ACCESS:
        r->rax = sys_access(a1, a2);
        break;
    case SYS_FACCESSAT:
        r->rax = sys_faccessat(a1, a2, a3);
        break;
    case SYS_UNLINK:
        r->rax = sys_unlink(a1);
        break;
    case SYS_UNLINKAT:
        r->rax = sys_unlinkat(a1, a2, a3);
        break;
    case SYS_SHUTDOWN:
        r->rax = sys_shutdown(a1, a2);
        break;
    case SYS_SENDTO:
        r->rax = sys_sendto(a1, a2, a3, a4, a5, a6);
        break;
    case SYS_RECVFROM:
        r->rax = sys_recvfrom(a1, a2, a3, a4, a5, a6);
        break;
    /* ---- process / TLS ---- */
    case SYS_ARCH_PRCTL:
        r->rax = sys_arch_prctl(a1, a2);
        break;
    case SYS_SET_TID_ADDRESS:
        r->rax = 1;
        break;
    case SYS_SET_ROBUST_LIST:
        r->rax = 0;
        break;
    case SYS_RSEQ:
        r->rax = ERR(ENOSYS_);
        break;
    case SYS_GETTID:
        r->rax = task_current() ? (u64)task_current()->pid : 1;
        break;
    case SYS_GETPPID:
        r->rax = task_current() ? (u64)task_current()->ppid : 0;
        break;
    case SYS_GETGROUPS:
        r->rax = sys_getgroups(a1, a2);
        break;
    case SYS_UTIMENSAT:
        r->rax = sys_utimensat(a1, a2, a3, a4);
        break;
    case SYS_STATFS:
        r->rax = sys_statfs(a1, a2);
        break;
    case SYS_FSTATFS:
        r->rax = sys_fstatfs(a1, a2);
        break;
    case SYS_GETUID:
    case SYS_GETEUID:
    case SYS_GETGID:
    case SYS_GETEGID:
    case SYS_SETUID:
    case SYS_SETGID:
    case SYS_SETREUID:
    case SYS_SETREGID:
    case SYS_SETGROUPS:
    case SYS_SETRESUID:
    case SYS_SETRESGID:
        r->rax = 0;
        break;

    /* ---- memory ---- */
    case SYS_BRK:
        r->rax = sys_brk(a1);
        break;
    case SYS_MMAP:
        r->rax = sys_mmap(a1, a2, a3, a4, a5, a6);
        break;
    case SYS_MUNMAP:
        r->rax = sys_munmap(a1, a2);
        break;
    case SYS_MPROTECT:
        r->rax = sys_mprotect(a1, a2, a3);
        break;

    /* ---- filesystem ---- */
    case SYS_STAT:
    case SYS_LSTAT: {
        char sp[RAMFS_MAX_NAME], sf[RAMFS_MAX_NAME];
        if (path_from_user(a1, sp, sizeof(sp)) == 0) {
            resolve_path(sp, sf, sizeof(sf));
            r->rax = stat_path_kernel(sf, a2);
        } else {
            r->rax = ERR(EFAULT_);
        }
        break;
    }
    case SYS_GETDENTS64:
        r->rax = sys_getdents64(a1, a2, a3);
        break;
    case 40:                                  /* sendfile */
        r->rax = sys_sendfile(a1, a2, a3, a4);
        break;
    case 284:                                /* eventfd */
        r->rax = sys_eventfd2(a1, 0);
        break;
    case 290:                                /* eventfd2 */
        r->rax = sys_eventfd2(a1, a2);
        break;
    case 282:                                /* signalfd */
    case 289:                                /* signalfd4 */
        r->rax = sys_signalfd4(a1, a2, a3, a4);
        break;
    case 283:                                /* timerfd_create */
        r->rax = sys_timerfd_create(a1, a2);
        break;
    case 286:                                /* timerfd_settime */
        r->rax = sys_timerfd_settime(a1, a2, a3, a4);
        break;
    case 287:                                /* timerfd_gettime */
        r->rax = sys_timerfd_gettime(a1, a2);
        break;
    case 99:                                 /* sysinfo */
        r->rax = sys_sysinfo(a1);
        break;
    case SYS_POLL:
        r->rax = sys_poll(a1, a2, a3);
        break;
    case SYS_SELECT:
        r->rax = sys_select(a1, a2, a3, a4, a5);
        break;
    case SYS_READLINK:
        r->rax = sys_readlink(a1, a2, a3);
        break;
    case SYS_READLINKAT:
        r->rax = sys_readlink(a2, a3, a4);
        break;    case SYS_FCNTL:
        r->rax = sys_fcntl(a1, a2, a3);
        break;
    case SYS_FSTAT:
        if (a1 == DIR_FD) { r->rax = sys_fstat_dir(a2); break; }
        r->rax = sys_fstat(a1, a2);
        break;
    case SYS_LSEEK:
        if (a1 == DIR_FD) { r->rax = (a3 == 0) ? a2 : 0; break; }
        r->rax = sys_lseek(a1, a2, a3);
        break;
    case SYS_OPENAT: {
        char dpath[RAMFS_MAX_NAME];
        if (path_from_user(a2, dpath, sizeof(dpath)) == 0) {
            u64 dfd = dir_open(dpath);
            if (dfd != (u64)-1) { r->rax = dfd; break; }
        }
        r->rax = sys_open(a2, a3);
        break;
    }
    case SYS_NEWFSTATAT: {
        char rel[RAMFS_MAX_NAME];
        char full[RAMFS_MAX_NAME];
        if (a2 && path_from_user(a2, rel, sizeof(rel)) == 0) {
            resolve_path(rel, full, sizeof(full));
            r->rax = stat_path_kernel(full, a3);
            break;
        }
        r->rax = sys_newfstatat(a1, a2, a3, a4);
        break;
    }
    case SYS_IOCTL:
        r->rax = sys_ioctl(a1, a2, a3);
        break;
    case SYS_GETCWD:
        r->rax = sys_getcwd(a1, a2);
        break;
    case SYS_CHDIR:
        r->rax = sys_chdir(a1);
        break;
    case SYS_READV:
        r->rax = sys_readv(a1, a2, a3);
        break;
    case SYS_WRITEV:
        r->rax = sys_writev(a1, a2, a3);
        break;

    /* ---- signals (v0.5: real delivery, kernel/signal.c) ---- */
    case SYS_RT_SIGACTION:
        r->rax = sys_rt_sigaction(a1, a2, a3, a4);
        break;
    case SYS_RT_SIGPROCMASK:
        r->rax = sys_rt_sigprocmask(a1, a2, a3, a4);
        break;
    case SYS_RT_SIGRETURN:
        /* Restores the interrupted context and returns its RAX. */
        r->rax = sys_rt_sigreturn(r);
        break;
    case SYS_SIGALTSTACK:
        r->rax = sys_sigaltstack(a1, a2);
        break;

    /* ---- time / randomness / limits ---- */
    case SYS_CLOCK_GETTIME:
        r->rax = sys_clock_gettime(a1, a2);
        break;
    case SYS_GETTIMEOFDAY:
        r->rax = sys_gettimeofday(a1, a2);
        break;
    case SYS_GETRANDOM:
        r->rax = sys_getrandom(a1, a2, a3);
        break;
    case SYS_GETRLIMIT:
        r->rax = sys_getrlimit(a1, a2);
        break;
    case SYS_PRLIMIT64:
        r->rax = sys_prlimit64(a1, a2, a3, a4);
        break;
    case SYS_UNAME:
        r->rax = sys_uname(a1);
        break;
    case SYS_NANOSLEEP:
        r->rax = sys_nanosleep(a1, a2);
        break;

    /* ---- process signalling / scheduling ---- */
    case SYS_KILL:
        r->rax = sys_kill(a1, a2);
        break;
    case SYS_TGKILL:
        r->rax = sys_tgkill(a1, a2, a3);
        break;
    case SYS_SCHED_YIELD:
        r->rax = 0;
        break;

    default:
        log_unknown((u32)n);
        r->rax = ERR(ENOSYS_);
        break;
    }

    /* v0.5: one pending unblocked signal is delivered on the way back to ring
     * 3 by rewriting this return frame (RIP/RSP/arg registers). */
    signal_deliver_pending(r);
}

void syscall_init(void)
{
    extern void isr128(void);
    extern void syscall_entry(void);

    /* int 0x80 remains available (works for the demo binaries too). */
    idt_set_gate(0x80, (void *)isr128, 3);

    /* Enable the x86-64 `syscall` instruction, as used by every real Linux
     * static binary: EFER.SCE, STAR (kernel CS/SS), LSTAR (entry point) and
     * FMASK (clear IF+DF during entry). */
    u64 efer = rdmsr_u64(0xC0000080);
    wrmsr_u64(0xC0000080, efer | 1);
    wrmsr_u64(0xC0000081, (u64)0x08 << 32);           /* SYSCALL CS=0x08, SS=0x10 */
    wrmsr_u64(0xC0000082, (u64)(usize)syscall_entry); /* LSTAR */
    wrmsr_u64(0xC0000084, 0x600);                     /* FMASK: IF | DF */
}
