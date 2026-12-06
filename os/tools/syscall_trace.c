/*
 * syscall_trace.c - self-contained x86-64 Linux ptrace syscall tracer.
 *
 * Built for the RudyOS ABI work: it records the real kernel ABI surface that a
 * static musl binary (os/build/busybox) actually uses, so the RudyOS kernel can
 * implement exactly what is required instead of guessing.
 *
 * Usage:
 *   syscall_trace [options] -- PROGRAM [ARGS...]
 *   syscall_trace [options] PROGRAM [ARGS...]      (same, if PROGRAM does not
 *                                                   start with '-')
 *
 * Options:
 *   --max N      stop tracing after N syscall entries, detach and let PROGRAM
 *                finish untraced (default: no limit)
 *   --out FILE   write the per-syscall trace to FILE (default: stdout)
 *   --raw        do not decode/annotate arguments (pure register dump)
 *   --deny LIST  seccomp probe: make the listed syscalls (comma-separated names
 *                or numbers) return -ENOSYS while still being traced; the token
 *                mmap_fixed fails only mmap(..., MAP_FIXED, ...) with -ENOMEM.
 *                Used to measure which syscalls a target really requires.
 *   -h, --help   show this help
 *
 * Build (verified with gcc 13.3 on WSL2 Ubuntu 24.04, kernel 5.15):
 *   gcc -O2 -Wall -Wextra -o /tmp/syscall_trace os/tools/syscall_trace.c
 *
 * Example:
 *   /tmp/syscall_trace --out /tmp/echo.trace -- /path/to/busybox echo hello
 *
 * Output format (one line per syscall-entry stop and per syscall-exit stop):
 *   ENTRY      1 nr= 59 execve                 rdi=0x... rsi=... ... path="/bin/busybox" argv=["..."]
 *   EVENT      2 PTRACE_EVENT_EXEC (execve image installed)
 *   EXIT       1 nr= 59 execve                 ret=0
 *   ENTRY     12 nr=  1 write                  ... fd=1 count=6 data="hello\n"
 *   EXIT      12 nr=  1 write                  ret=6
 *
 * The register dump is always exactly the six x86-64 syscall argument registers
 * in ABI order (rdi, rsi, rdx, r10, r8, r9), taken from PTRACE_GETREGS.
 *
 * Entry/exit classification uses PTRACE_GET_SYSCALL_INFO (Linux >= 5.3), which
 * is unambiguous. If the kernel refuses it, the tracer falls back to a toggling
 * state machine; that fallback cannot reliably classify the stops around execve,
 * so the resulting trace is marked "syscall_info=fallback" in the summary.
 * The PTRACE_EVENT_EXEC stop is reported as an EVENT line and is not counted as
 * a syscall exit; the execve exit stop (when the kernel emits one) follows it.
 *
 * Limitations: only the initial process is traced; fork/vfork children are not
 * followed. Decoded strings are best-effort (unreadable memory is skipped).
 * The tracer is single-threaded and intended for diagnostics, not for tracing
 * whole process trees.
 *
 * License: same as the RudyOS repository (MIT).
 */

#define _GNU_SOURCE

#include <errno.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>

#include <sys/prctl.h>
#include <sys/ptrace.h>
#include <sys/types.h>
#include <sys/user.h>
#include <sys/wait.h>

#ifndef PTRACE_O_TRACESYSGOOD
#define PTRACE_O_TRACESYSGOOD 0x00000001
#endif
#ifndef PTRACE_O_TRACEEXEC
#define PTRACE_O_TRACEEXEC 0x00000010
#endif
#ifndef PTRACE_O_EXITKILL
#define PTRACE_O_EXITKILL 0x00100000
#endif
#ifndef PTRACE_EVENT_EXEC
#define PTRACE_EVENT_EXEC 4
#endif

/* PTRACE_GET_SYSCALL_INFO is not declared by every libc; use the raw request. */
#define TRACE_REQ_GET_SYSCALL_INFO 0x420e
#define TRACE_SYSCALL_INFO_ENTRY 1
#define TRACE_SYSCALL_INFO_EXIT 2

/* Kernel layout of struct ptrace_syscall_info (include/uapi/linux/ptrace.h). */
struct tracer_syscall_info {
    uint8_t op;
    uint8_t pad[3];
    uint32_t arch;
    uint64_t instruction_pointer;
    uint64_t stack_pointer;
    union {
        struct {
            uint64_t nr;
            uint64_t args[6];
        } entry;
        struct {
            int64_t rval;
            uint8_t is_error;
        } exit;
        struct {
            uint64_t nr;
            uint64_t args[6];
            uint32_t ret_data;
        } seccomp;
    } u;
};

/* ------------------------------------------------------------------ */
/* x86-64 syscall-number -> name table.
 *
 * Generated from the Linux UAPI header asm/unistd_64.h (kernel 6.8 headers on
 * Ubuntu 24.04). x86-64 numbers 335..423 are intentionally unassigned by the
 * architecture, so they map to NULL ("unknown_<nr>").
 */
static const char *const g_syscall_names[] = {
    /*   0 */ "read", /*   1 */ "write", /*   2 */ "open", /*   3 */ "close",
    /*   4 */ "stat", /*   5 */ "fstat", /*   6 */ "lstat", /*   7 */ "poll",
    /*   8 */ "lseek", /*   9 */ "mmap", /*  10 */ "mprotect", /*  11 */ "munmap",
    /*  12 */ "brk", /*  13 */ "rt_sigaction", /*  14 */ "rt_sigprocmask", /*  15 */ "rt_sigreturn",
    /*  16 */ "ioctl", /*  17 */ "pread64", /*  18 */ "pwrite64", /*  19 */ "readv",
    /*  20 */ "writev", /*  21 */ "access", /*  22 */ "pipe", /*  23 */ "select",
    /*  24 */ "sched_yield", /*  25 */ "mremap", /*  26 */ "msync", /*  27 */ "mincore",
    /*  28 */ "madvise", /*  29 */ "shmget", /*  30 */ "shmat", /*  31 */ "shmctl",
    /*  32 */ "dup", /*  33 */ "dup2", /*  34 */ "pause", /*  35 */ "nanosleep",
    /*  36 */ "getitimer", /*  37 */ "alarm", /*  38 */ "setitimer", /*  39 */ "getpid",
    /*  40 */ "sendfile", /*  41 */ "socket", /*  42 */ "connect", /*  43 */ "accept",
    /*  44 */ "sendto", /*  45 */ "recvfrom", /*  46 */ "sendmsg", /*  47 */ "recvmsg",
    /*  48 */ "shutdown", /*  49 */ "bind", /*  50 */ "listen", /*  51 */ "getsockname",
    /*  52 */ "getpeername", /*  53 */ "socketpair", /*  54 */ "setsockopt", /*  55 */ "getsockopt",
    /*  56 */ "clone", /*  57 */ "fork", /*  58 */ "vfork", /*  59 */ "execve",
    /*  60 */ "exit", /*  61 */ "wait4", /*  62 */ "kill", /*  63 */ "uname",
    /*  64 */ "semget", /*  65 */ "semop", /*  66 */ "semctl", /*  67 */ "shmdt",
    /*  68 */ "msgget", /*  69 */ "msgsnd", /*  70 */ "msgrcv", /*  71 */ "msgctl",
    /*  72 */ "fcntl", /*  73 */ "flock", /*  74 */ "fsync", /*  75 */ "fdatasync",
    /*  76 */ "truncate", /*  77 */ "ftruncate", /*  78 */ "getdents", /*  79 */ "getcwd",
    /*  80 */ "chdir", /*  81 */ "fchdir", /*  82 */ "rename", /*  83 */ "mkdir",
    /*  84 */ "rmdir", /*  85 */ "creat", /*  86 */ "link", /*  87 */ "unlink",
    /*  88 */ "symlink", /*  89 */ "readlink", /*  90 */ "chmod", /*  91 */ "fchmod",
    /*  92 */ "chown", /*  93 */ "fchown", /*  94 */ "lchown", /*  95 */ "umask",
    /*  96 */ "gettimeofday", /*  97 */ "getrlimit", /*  98 */ "getrusage", /*  99 */ "sysinfo",
    /* 100 */ "times", /* 101 */ "ptrace", /* 102 */ "getuid", /* 103 */ "syslog",
    /* 104 */ "getgid", /* 105 */ "setuid", /* 106 */ "setgid", /* 107 */ "geteuid",
    /* 108 */ "getegid", /* 109 */ "setpgid", /* 110 */ "getppid", /* 111 */ "getpgrp",
    /* 112 */ "setsid", /* 113 */ "setreuid", /* 114 */ "setregid", /* 115 */ "getgroups",
    /* 116 */ "setgroups", /* 117 */ "setresuid", /* 118 */ "getresuid", /* 119 */ "setresgid",
    /* 120 */ "getresgid", /* 121 */ "getpgid", /* 122 */ "setfsuid", /* 123 */ "setfsgid",
    /* 124 */ "getsid", /* 125 */ "capget", /* 126 */ "capset", /* 127 */ "rt_sigpending",
    /* 128 */ "rt_sigtimedwait", /* 129 */ "rt_sigqueueinfo", /* 130 */ "rt_sigsuspend", /* 131 */ "sigaltstack",
    /* 132 */ "utime", /* 133 */ "mknod", /* 134 */ "uselib", /* 135 */ "personality",
    /* 136 */ "ustat", /* 137 */ "statfs", /* 138 */ "fstatfs", /* 139 */ "sysfs",
    /* 140 */ "getpriority", /* 141 */ "setpriority", /* 142 */ "sched_setparam", /* 143 */ "sched_getparam",
    /* 144 */ "sched_setscheduler", /* 145 */ "sched_getscheduler", /* 146 */ "sched_get_priority_max", /* 147 */ "sched_get_priority_min",
    /* 148 */ "sched_rr_get_interval", /* 149 */ "mlock", /* 150 */ "munlock", /* 151 */ "mlockall",
    /* 152 */ "munlockall", /* 153 */ "vhangup", /* 154 */ "modify_ldt", /* 155 */ "pivot_root",
    /* 156 */ "_sysctl", /* 157 */ "prctl", /* 158 */ "arch_prctl", /* 159 */ "adjtimex",
    /* 160 */ "setrlimit", /* 161 */ "chroot", /* 162 */ "sync", /* 163 */ "acct",
    /* 164 */ "settimeofday", /* 165 */ "mount", /* 166 */ "umount2", /* 167 */ "swapon",
    /* 168 */ "swapoff", /* 169 */ "reboot", /* 170 */ "sethostname", /* 171 */ "setdomainname",
    /* 172 */ "iopl", /* 173 */ "ioperm", /* 174 */ "create_module", /* 175 */ "init_module",
    /* 176 */ "delete_module", /* 177 */ "get_kernel_syms", /* 178 */ "query_module", /* 179 */ "quotactl",
    /* 180 */ "nfsservctl", /* 181 */ "getpmsg", /* 182 */ "putpmsg", /* 183 */ "afs_syscall",
    /* 184 */ "tuxcall", /* 185 */ "security", /* 186 */ "gettid", /* 187 */ "readahead",
    /* 188 */ "setxattr", /* 189 */ "lsetxattr", /* 190 */ "fsetxattr", /* 191 */ "getxattr",
    /* 192 */ "lgetxattr", /* 193 */ "fgetxattr", /* 194 */ "listxattr", /* 195 */ "llistxattr",
    /* 196 */ "flistxattr", /* 197 */ "removexattr", /* 198 */ "lremovexattr", /* 199 */ "fremovexattr",
    /* 200 */ "tkill", /* 201 */ "time", /* 202 */ "futex", /* 203 */ "sched_setaffinity",
    /* 204 */ "sched_getaffinity", /* 205 */ "set_thread_area", /* 206 */ "io_setup", /* 207 */ "io_destroy",
    /* 208 */ "io_getevents", /* 209 */ "io_submit", /* 210 */ "io_cancel", /* 211 */ "get_thread_area",
    /* 212 */ "lookup_dcookie", /* 213 */ "epoll_create", /* 214 */ "epoll_ctl_old", /* 215 */ "epoll_wait_old",
    /* 216 */ "remap_file_pages", /* 217 */ "getdents64", /* 218 */ "set_tid_address", /* 219 */ "restart_syscall",
    /* 220 */ "semtimedop", /* 221 */ "fadvise64", /* 222 */ "timer_create", /* 223 */ "timer_settime",
    /* 224 */ "timer_gettime", /* 225 */ "timer_getoverrun", /* 226 */ "timer_delete", /* 227 */ "clock_settime",
    /* 228 */ "clock_gettime", /* 229 */ "clock_getres", /* 230 */ "clock_nanosleep", /* 231 */ "exit_group",
    /* 232 */ "epoll_wait", /* 233 */ "epoll_ctl", /* 234 */ "tgkill", /* 235 */ "utimes",
    /* 236 */ "vserver", /* 237 */ "mbind", /* 238 */ "set_mempolicy", /* 239 */ "get_mempolicy",
    /* 240 */ "mq_open", /* 241 */ "mq_unlink", /* 242 */ "mq_timedsend", /* 243 */ "mq_timedreceive",
    /* 244 */ "mq_notify", /* 245 */ "mq_getsetattr", /* 246 */ "kexec_load", /* 247 */ "waitid",
    /* 248 */ "add_key", /* 249 */ "request_key", /* 250 */ "keyctl", /* 251 */ "ioprio_set",
    /* 252 */ "ioprio_get", /* 253 */ "inotify_init", /* 254 */ "inotify_add_watch", /* 255 */ "inotify_rm_watch",
    /* 256 */ "migrate_pages", /* 257 */ "openat", /* 258 */ "mkdirat", /* 259 */ "mknodat",
    /* 260 */ "fchownat", /* 261 */ "futimesat", /* 262 */ "newfstatat", /* 263 */ "unlinkat",
    /* 264 */ "renameat", /* 265 */ "linkat", /* 266 */ "symlinkat", /* 267 */ "readlinkat",
    /* 268 */ "fchmodat", /* 269 */ "faccessat", /* 270 */ "pselect6", /* 271 */ "ppoll",
    /* 272 */ "unshare", /* 273 */ "set_robust_list", /* 274 */ "get_robust_list", /* 275 */ "splice",
    /* 276 */ "tee", /* 277 */ "sync_file_range", /* 278 */ "vmsplice", /* 279 */ "move_pages",
    /* 280 */ "utimensat", /* 281 */ "epoll_pwait", /* 282 */ "signalfd", /* 283 */ "timerfd_create",
    /* 284 */ "eventfd", /* 285 */ "fallocate", /* 286 */ "timerfd_settime", /* 287 */ "timerfd_gettime",
    /* 288 */ "accept4", /* 289 */ "signalfd4", /* 290 */ "eventfd2", /* 291 */ "epoll_create1",
    /* 292 */ "dup3", /* 293 */ "pipe2", /* 294 */ "inotify_init1", /* 295 */ "preadv",
    /* 296 */ "pwritev", /* 297 */ "rt_tgsigqueueinfo", /* 298 */ "perf_event_open", /* 299 */ "recvmmsg",
    /* 300 */ "fanotify_init", /* 301 */ "fanotify_mark", /* 302 */ "prlimit64", /* 303 */ "name_to_handle_at",
    /* 304 */ "open_by_handle_at", /* 305 */ "clock_adjtime", /* 306 */ "syncfs", /* 307 */ "sendmmsg",
    /* 308 */ "setns", /* 309 */ "getcpu", /* 310 */ "process_vm_readv", /* 311 */ "process_vm_writev",
    /* 312 */ "kcmp", /* 313 */ "finit_module", /* 314 */ "sched_setattr", /* 315 */ "sched_getattr",
    /* 316 */ "renameat2", /* 317 */ "seccomp", /* 318 */ "getrandom", /* 319 */ "memfd_create",
    /* 320 */ "kexec_file_load", /* 321 */ "bpf", /* 322 */ "execveat", /* 323 */ "userfaultfd",
    /* 324 */ "membarrier", /* 325 */ "mlock2", /* 326 */ "copy_file_range", /* 327 */ "preadv2",
    /* 328 */ "pwritev2", /* 329 */ "pkey_mprotect", /* 330 */ "pkey_alloc", /* 331 */ "pkey_free",
    /* 332 */ "statx", /* 333 */ "io_pgetevents", /* 334 */ "rseq", /* 335 */ NULL,
    /* 336 */ NULL, /* 337 */ NULL, /* 338 */ NULL, /* 339 */ NULL,
    /* 340 */ NULL, /* 341 */ NULL, /* 342 */ NULL, /* 343 */ NULL,
    /* 344 */ NULL, /* 345 */ NULL, /* 346 */ NULL, /* 347 */ NULL,
    /* 348 */ NULL, /* 349 */ NULL, /* 350 */ NULL, /* 351 */ NULL,
    /* 352 */ NULL, /* 353 */ NULL, /* 354 */ NULL, /* 355 */ NULL,
    /* 356 */ NULL, /* 357 */ NULL, /* 358 */ NULL, /* 359 */ NULL,
    /* 360 */ NULL, /* 361 */ NULL, /* 362 */ NULL, /* 363 */ NULL,
    /* 364 */ NULL, /* 365 */ NULL, /* 366 */ NULL, /* 367 */ NULL,
    /* 368 */ NULL, /* 369 */ NULL, /* 370 */ NULL, /* 371 */ NULL,
    /* 372 */ NULL, /* 373 */ NULL, /* 374 */ NULL, /* 375 */ NULL,
    /* 376 */ NULL, /* 377 */ NULL, /* 378 */ NULL, /* 379 */ NULL,
    /* 380 */ NULL, /* 381 */ NULL, /* 382 */ NULL, /* 383 */ NULL,
    /* 384 */ NULL, /* 385 */ NULL, /* 386 */ NULL, /* 387 */ NULL,
    /* 388 */ NULL, /* 389 */ NULL, /* 390 */ NULL, /* 391 */ NULL,
    /* 392 */ NULL, /* 393 */ NULL, /* 394 */ NULL, /* 395 */ NULL,
    /* 396 */ NULL, /* 397 */ NULL, /* 398 */ NULL, /* 399 */ NULL,
    /* 400 */ NULL, /* 401 */ NULL, /* 402 */ NULL, /* 403 */ NULL,
    /* 404 */ NULL, /* 405 */ NULL, /* 406 */ NULL, /* 407 */ NULL,
    /* 408 */ NULL, /* 409 */ NULL, /* 410 */ NULL, /* 411 */ NULL,
    /* 412 */ NULL, /* 413 */ NULL, /* 414 */ NULL, /* 415 */ NULL,
    /* 416 */ NULL, /* 417 */ NULL, /* 418 */ NULL, /* 419 */ NULL,
    /* 420 */ NULL, /* 421 */ NULL, /* 422 */ NULL, /* 423 */ NULL,
    /* 424 */ "pidfd_send_signal", /* 425 */ "io_uring_setup", /* 426 */ "io_uring_enter", /* 427 */ "io_uring_register",
    /* 428 */ "open_tree", /* 429 */ "move_mount", /* 430 */ "fsopen", /* 431 */ "fsconfig",
    /* 432 */ "fsmount", /* 433 */ "fspick", /* 434 */ "pidfd_open", /* 435 */ "clone3",
    /* 436 */ "close_range", /* 437 */ "openat2", /* 438 */ "pidfd_getfd", /* 439 */ "faccessat2",
    /* 440 */ "process_madvise", /* 441 */ "epoll_pwait2", /* 442 */ "mount_setattr", /* 443 */ "quotactl_fd",
    /* 444 */ "landlock_create_ruleset", /* 445 */ "landlock_add_rule", /* 446 */ "landlock_restrict_self", /* 447 */ "memfd_secret",
    /* 448 */ "process_mrelease", /* 449 */ "futex_waitv", /* 450 */ "set_mempolicy_home_node", /* 451 */ "cachestat",
    /* 452 */ "fchmodat2", /* 453 */ "map_shadow_stack", /* 454 */ "futex_wake", /* 455 */ "futex_wait",
    /* 456 */ "futex_requeue", /* 457 */ "statmount", /* 458 */ "listmount", /* 459 */ "lsm_get_self_attr",
    /* 460 */ "lsm_set_self_attr", /* 461 */ "lsm_list_modules",
};

#define SYSCALL_NAME_COUNT (sizeof(g_syscall_names) / sizeof(g_syscall_names[0]))

static const char *syscall_name(long nr)
{
    static char unknown[32];
    if (nr >= 0 && (unsigned long)nr < SYSCALL_NAME_COUNT && g_syscall_names[nr])
        return g_syscall_names[nr];
    snprintf(unknown, sizeof unknown, "unknown_%ld", nr);
    return unknown;
}

/* ------------------------------------------------------------------ */
/* Tracer state. */

static FILE *g_out;
static long g_max;              /* --max, 0 = unlimited */
static long g_entries;          /* syscall-entry stops seen */
static long g_exit_stops;       /* syscall-exit stops seen */
static bool g_raw;              /* --raw disables argument decoding */
static bool g_gsi_ok = true;    /* PTRACE_GET_SYSCALL_INFO usable */
static bool g_detached;         /* hit --max and detached */
static bool g_last_was_execve;  /* entry was execve; exec event pending */
static long g_counts[1024];
static long g_seen[1024];
static int g_nseen;

/* --deny: make the child observe -ENOSYS for these syscall numbers. Used to
 * probe which calls a target really needs from the kernel; requires no
 * privileges (PR_SET_NO_NEW_PRIVS + SECCOMP_MODE_FILTER). */
static unsigned int g_deny[128];
static int g_ndenials;
static bool g_deny_mmap_fixed;  /* --deny token "mmap_fixed": fail only
                                 * mmap(... MAP_FIXED ...) with -ENOMEM */

static void print_summary(int exited, int exit_code, int signaled, int term_sig);

/* ------------------------------------------------------------------ */
/* Small utilities. */

static void put(char *buf, size_t cap, const char *fmt, ...)
{
    size_t len = strlen(buf);
    va_list ap;

    if (len + 1 >= cap)
        return;
    va_start(ap, fmt);
    vsnprintf(buf + len, cap - len, fmt, ap);
    va_end(ap);
}

/* Read len bytes from the traced process. Returns 0 on success. */
static int mem_read(pid_t pid, unsigned long addr, void *dst, size_t len)
{
    unsigned char *p = dst;
    size_t done = 0;

    if (addr == 0)
        return -1;
    while (done < len) {
        long word;
        size_t chunk;

        errno = 0;
        word = ptrace(PTRACE_PEEKDATA, pid, (void *)(uintptr_t)(addr + done), NULL);
        if (word == -1 && errno != 0)
            return -1;
        chunk = len - done;
        if (chunk > sizeof(word))
            chunk = sizeof(word);
        memcpy(p + done, &word, chunk);
        done += chunk;
    }
    return 0;
}

/* Read a NUL-terminated string from the traced process. Returns length or -1. */
static int str_read(pid_t pid, unsigned long addr, char *dst, size_t cap)
{
    size_t n = 0;

    if (addr == 0 || cap < 2)
        return -1;
    while (n + 1 < cap) {
        unsigned long word;
        long r;
        const unsigned char *b;
        size_t i;

        errno = 0;
        r = ptrace(PTRACE_PEEKDATA, pid, (void *)(uintptr_t)(addr + n), NULL);
        if (r == -1 && errno != 0)
            break;
        word = (unsigned long)r;
        b = (const unsigned char *)&word;
        for (i = 0; i < sizeof(word) && n + 1 < cap; i++) {
            dst[n++] = (char)b[i];
            if (b[i] == 0) {
                dst[n - 1] = 0;
                return (int)n - 1;
            }
        }
    }
    dst[n] = 0;
    return n ? (int)n : -1;
}

/* Escape up to n bytes of src into dst (no surrounding quotes). */
static void esc_str(const unsigned char *src, size_t n, char *dst, size_t cap)
{
    size_t o = 0, i;

    for (i = 0; i < n && o + 6 < cap; i++) {
        unsigned char c = src[i];

        switch (c) {
        case '\n': dst[o++] = '\\'; dst[o++] = 'n'; break;
        case '\t': dst[o++] = '\\'; dst[o++] = 't'; break;
        case '\r': dst[o++] = '\\'; dst[o++] = 'r'; break;
        case '\\': dst[o++] = '\\'; dst[o++] = '\\'; break;
        case '"':  dst[o++] = '\\'; dst[o++] = '"'; break;
        default:
            if (c >= 32 && c < 127) {
                dst[o++] = (char)c;
            } else {
                o += (size_t)snprintf(dst + o, cap - o, "\\x%02x", c);
            }
            break;
        }
    }
    if (o >= cap)
        o = cap - 1;
    dst[o] = 0;
}

static void dec_cstr(char *out, size_t cap, pid_t pid, const char *key,
                     unsigned long addr)
{
    char s[256], e[600];

    if (str_read(pid, addr, s, sizeof s) < 0)
        return;
    esc_str((const unsigned char *)s, strlen(s), e, sizeof e);
    put(out, cap, " %s=\"%s\"", key, e);
}

static void dec_argv(char *out, size_t cap, pid_t pid, unsigned long addr)
{
    char e[600];
    int i;

    if (addr == 0)
        return;
    put(out, cap, " argv=[");
    for (i = 0; i < 8; i++) {
        unsigned long ptr = 0;
        char s[128];

        if (mem_read(pid, addr + (unsigned long)i * sizeof(unsigned long),
                     &ptr, sizeof ptr) < 0 || ptr == 0)
            break;
        if (str_read(pid, ptr, s, sizeof s) < 0)
            break;
        esc_str((const unsigned char *)s, strlen(s), e, sizeof e);
        put(out, cap, "%s\"%s\"", i ? "," : "", e);
    }
    put(out, cap, "]");
}

/* ------------------------------------------------------------------ */
/* Flag decoding. */

struct flag_desc {
    unsigned long bit;
    const char *name;
};

static void fmt_flags(char *dst, size_t cap, unsigned long val,
                      const struct flag_desc *tbl, const char *zero_name)
{
    unsigned long rem = val;
    const struct flag_desc *f;

    dst[0] = 0;
    if (val == 0) {
        snprintf(dst, cap, "%s", zero_name ? zero_name : "0");
        return;
    }
    for (f = tbl; f->name; f++) {
        if ((rem & f->bit) == f->bit) {
            put(dst, cap, "%s%s", dst[0] ? "|" : "", f->name);
            rem &= ~f->bit;
        }
    }
    if (rem)
        put(dst, cap, "%s0x%lx", dst[0] ? "|" : "", rem);
}

static void fmt_mmap_flags(char *dst, size_t cap, unsigned long val)
{
    static const struct flag_desc f[] = {
        {0x00000010UL, "MAP_FIXED"},
        {0x00000020UL, "MAP_ANONYMOUS"},
        {0x00000040UL, "MAP_32BIT"},
        {0x00000100UL, "MAP_GROWSDOWN"},
        {0x00000800UL, "MAP_DENYWRITE"},
        {0x00001000UL, "MAP_EXECUTABLE"},
        {0x00002000UL, "MAP_LOCKED"},
        {0x00004000UL, "MAP_NORESERVE"},
        {0x00008000UL, "MAP_POPULATE"},
        {0x00010000UL, "MAP_NONBLOCK"},
        {0x00020000UL, "MAP_STACK"},
        {0x00040000UL, "MAP_HUGETLB"},
        {0x00080000UL, "MAP_SYNC"},
        {0x00100000UL, "MAP_FIXED_NOREPLACE"},
        {0x04000000UL, "MAP_UNINITIALIZED"},
        {0, NULL}
    };
    unsigned long type = val & 0xfUL;
    char typebuf[40], tail[256];

    if (type == 3)
        snprintf(typebuf, sizeof typebuf, "MAP_SHARED_VALIDATE");
    else if (type & 2)
        snprintf(typebuf, sizeof typebuf, "MAP_PRIVATE");
    else if (type & 1)
        snprintf(typebuf, sizeof typebuf, "MAP_SHARED");
    else
        snprintf(typebuf, sizeof typebuf, "MAP_TYPE_%lu", type);

    tail[0] = 0;
    fmt_flags(tail, sizeof tail, val & ~0xfUL, f, NULL);
    if (tail[0] && strcmp(tail, "0") != 0)
        snprintf(dst, cap, "%s|%s", typebuf, tail);
    else
        snprintf(dst, cap, "%s", typebuf);
}

static void fmt_open_flags(char *dst, size_t cap, unsigned long val)
{
    static const struct flag_desc f[] = {
        {0x00000040UL, "O_CREAT"},
        {0x00000080UL, "O_EXCL"},
        {0x00000100UL, "O_NOCTTY"},
        {0x00000200UL, "O_TRUNC"},
        {0x00000400UL, "O_APPEND"},
        {0x00000800UL, "O_NONBLOCK"},
        {0x00001000UL, "O_DSYNC"},
        {0x00002000UL, "O_FASYNC"},
        {0x00004000UL, "O_DIRECT"},
        {0x00008000UL, "O_LARGEFILE"},
        {0x00010000UL, "O_DIRECTORY"},
        {0x00020000UL, "O_NOFOLLOW"},
        {0x00040000UL, "O_NOATIME"},
        {0x00080000UL, "O_CLOEXEC"},
        {0x00200000UL, "O_PATH"},
        {0x00410000UL, "O_TMPFILE"},
        {0, NULL}
    };
    unsigned long acc = val & 3UL;

    dst[0] = 0;
    put(dst, cap, "%s", acc == 0 ? "O_RDONLY" :
                          acc == 1 ? "O_WRONLY" : "O_RDWR");
    if (val & ~3UL) {
        char tail[256];
        tail[0] = 0;
        fmt_flags(tail, sizeof tail, val & ~3UL, f, NULL);
        put(dst, cap, "|%s", tail);
    }
}

static void fmt_access_mode(char *dst, size_t cap, unsigned long val)
{
    dst[0] = 0;
    if (val == 0) {
        snprintf(dst, cap, "F_OK");
        return;
    }
    if (val & 4)
        put(dst, cap, "R_OK");
    if (val & 2)
        put(dst, cap, "%sW_OK", dst[0] ? "|" : "");
    if (val & 1)
        put(dst, cap, "%sX_OK", dst[0] ? "|" : "");
    if (val & ~7UL)
        put(dst, cap, "%s0x%lx", dst[0] ? "|" : "", val & ~7UL);
}

static const char *signal_name(long sig)
{
    static const char *const names[] = {
        "0", "SIGHUP", "SIGINT", "SIGQUIT", "SIGILL", "SIGTRAP", "SIGABRT",
        "SIGBUS", "SIGFPE", "SIGKILL", "SIGUSR1", "SIGSEGV", "SIGUSR2",
        "SIGPIPE", "SIGALRM", "SIGTERM", "SIGSTKFLT", "SIGCHLD", "SIGCONT",
        "SIGSTOP", "SIGTSTP", "SIGTTIN", "SIGTTOU", "SIGURG", "SIGXCPU",
        "SIGXFSZ", "SIGVTALRM", "SIGPROF", "SIGWINCH", "SIGIO", "SIGPWR",
        "SIGSYS"
    };
    static char rt[40];

    if (sig >= 0 && sig <= 31)
        return names[sig];
    if (sig < 0)
        sig = 0;
    if (sig > 1024)
        sig = 1024;
    snprintf(rt, sizeof rt, "SIGRT_%ld", sig - 34);
    return rt;
}

static const char *arch_prctl_name(unsigned long code)
{
    switch (code) {
    case 0x1001: return "ARCH_SET_GS";
    case 0x1002: return "ARCH_SET_FS";
    case 0x1003: return "ARCH_GET_FS";
    case 0x1004: return "ARCH_GET_GS";
    case 0x1011: return "ARCH_GET_CPUID";
    case 0x1012: return "ARCH_SET_CPUID";
    case 0x2001: return "ARCH_MAP_VDSO_X32";
    case 0x2002: return "ARCH_MAP_VDSO_32";
    case 0x2003: return "ARCH_MAP_VDSO_64";
    default: return NULL;
    }
}

static const char *prctl_name(unsigned long opt)
{
    switch (opt) {
    case 1: return "PR_SET_PDEATHSIG";
    case 2: return "PR_GET_PDEATHSIG";
    case 3: return "PR_GET_DUMPABLE";
    case 4: return "PR_SET_DUMPABLE";
    case 15: return "PR_SET_NAME";
    case 16: return "PR_GET_NAME";
    case 22: return "PR_SET_SECCOMP";
    case 23: return "PR_CAPBSET_READ";
    case 24: return "PR_CAPBSET_DROP";
    case 29: return "PR_SET_SECUREBITS";
    case 38: return "PR_SET_NO_NEW_PRIVS";
    case 39: return "PR_GET_NO_NEW_PRIVS";
    case 0x53564d41UL: return "PR_SET_VMA";
    default: return NULL;
    }
}

static const char *clock_name(long id)
{
    switch (id) {
    case 0: return "CLOCK_REALTIME";
    case 1: return "CLOCK_MONOTONIC";
    case 2: return "CLOCK_PROCESS_CPUTIME_ID";
    case 3: return "CLOCK_THREAD_CPUTIME_ID";
    case 4: return "CLOCK_MONOTONIC_RAW";
    case 5: return "CLOCK_REALTIME_COARSE";
    case 6: return "CLOCK_MONOTONIC_COARSE";
    case 7: return "CLOCK_BOOTTIME";
    case 8: return "CLOCK_REALTIME_ALARM";
    case 9: return "CLOCK_BOOTTIME_ALARM";
    case 11: return "CLOCK_TAI";
    default: return NULL;
    }
}

static void dec_futex_op(char *out, size_t cap, unsigned long raw)
{
    static const struct flag_desc cmds[] = {
        {0x00, "FUTEX_WAIT"}, {0x01, "FUTEX_WAKE"}, {0x02, "FUTEX_FD"},
        {0x03, "FUTEX_REQUEUE"}, {0x04, "FUTEX_CMP_REQUEUE"},
        {0x05, "FUTEX_WAKE_OP"}, {0x06, "FUTEX_LOCK_PI"},
        {0x07, "FUTEX_UNLOCK_PI"}, {0x08, "FUTEX_TRYLOCK_PI"},
        {0x09, "FUTEX_WAIT_BITSET"}, {0x0a, "FUTEX_WAKE_BITSET"},
        {0x0b, "FUTEX_WAIT_REQUEUE_PI"}, {0x0c, "FUTEX_CMP_REQUEUE_PI"},
        {0, NULL}
    };
    const char *cmd = "FUTEX_CMD";
    const struct flag_desc *f;
    unsigned long base = raw & 0x7fUL;

    for (f = cmds; f->name; f++) {
        if (f->bit == base) {
            cmd = f->name;
            break;
        }
    }
    put(out, cap, "%s", cmd);
    if (raw & 128UL)
        put(out, cap, "|FUTEX_PRIVATE_FLAG");
    if (raw & 256UL)
        put(out, cap, "|FUTEX_CLOCK_REALTIME");
}

static void dec_clone_flags(char *out, size_t cap, unsigned long raw)
{
    static const struct flag_desc f[] = {
        {0x00000100UL, "CLONE_VM"}, {0x00000200UL, "CLONE_FS"},
        {0x00000400UL, "CLONE_FILES"}, {0x00000800UL, "CLONE_SIGHAND"},
        {0x00002000UL, "CLONE_PTRACE"}, {0x00004000UL, "CLONE_VFORK"},
        {0x00008000UL, "CLONE_PARENT"}, {0x00010000UL, "CLONE_THREAD"},
        {0x00020000UL, "CLONE_NEWNS"}, {0x00040000UL, "CLONE_SYSVSEM"},
        {0x00080000UL, "CLONE_SETTLS"}, {0x00100000UL, "CLONE_PARENT_SETTID"},
        {0x00200000UL, "CLONE_CHILD_CLEARTID"}, {0x00400000UL, "CLONE_DETACHED"},
        {0x00800000UL, "CLONE_UNTRACED"}, {0x01000000UL, "CLONE_CHILD_SETTID"},
        {0x02000000UL, "CLONE_NEWCGROUP"}, {0x04000000UL, "CLONE_NEWUTS"},
        {0x08000000UL, "CLONE_NEWIPC"}, {0x10000000UL, "CLONE_NEWUSER"},
        {0x20000000UL, "CLONE_NEWPID"}, {0x40000000UL, "CLONE_NEWNET"},
        {0x80000000UL, "CLONE_IO"},
        {0, NULL}
    };
    fmt_flags(out, cap, raw, f, "0");
}

/* ------------------------------------------------------------------ */
/* Per-syscall argument annotation. */

static void put_dirfd(char *out, size_t cap, long fd)
{
    if (fd == -100)
        put(out, cap, " dirfd=AT_FDCWD");
    else
        put(out, cap, " dirfd=%ld", fd);
}

/* The kernel passes int-typed syscall arguments sign-extended in 64-bit
 * registers only for some call sites; the low 32 bits are authoritative. */
static long as_int(unsigned long v)
{
    return (long)(int)v;
}

static void dec_sigaction(char *out, size_t cap, pid_t pid,
                          unsigned long act, unsigned long sigsetsize)
{
    struct k_sigaction {
        unsigned long handler;
        unsigned long flags;
        unsigned long restorer;
        unsigned long mask;
    } sa;
    static const struct flag_desc sa_flags[] = {
        {0x00000001UL, "SA_NOCLDSTOP"}, {0x00000002UL, "SA_NOCLDWAIT"},
        {0x00000004UL, "SA_SIGINFO"}, {0x04000000UL, "SA_RESTORER"},
        {0x08000000UL, "SA_ONSTACK"}, {0x10000000UL, "SA_RESTART"},
        {0x40000000UL, "SA_NODEFER"}, {0x80000000UL, "SA_RESETHAND"},
        {0, NULL}
    };
    char fbuf[128];

    put(out, cap, " sigsetsize=%lu", sigsetsize);
    if (act == 0 || mem_read(pid, act, &sa, sizeof sa) < 0)
        return;
    put(out, cap, " sa_handler=0x%lx", sa.handler);
    fmt_flags(fbuf, sizeof fbuf, sa.flags, sa_flags, "0");
    put(out, cap, " sa_flags=0x%lx(%s)", sa.flags, fbuf);
    put(out, cap, " sa_restorer=0x%lx", sa.restorer);
    put(out, cap, " sa_mask=0x%lx", sa.mask);
}

static void decode_args(char *out, size_t cap, pid_t pid, long nr,
                        const unsigned long a[6])
{
    char fbuf[256], tmp[128];

    switch (nr) {
    case 0: /* read */
        put(out, cap, " fd=%ld count=%lu", as_int(a[0]), a[2]);
        break;
    case 1: { /* write */
        put(out, cap, " fd=%ld count=%lu", as_int(a[0]), a[2]);
        if (as_int(a[0]) == 1 || as_int(a[0]) == 2 || as_int(a[0]) == 0) {
            char data[256], esc[600];
            size_t n = a[2] < sizeof data - 1 ? (size_t)a[2] : sizeof data - 1;
            if (n && mem_read(pid, a[1], data, n) == 0) {
                esc_str((const unsigned char *)data, n, esc, sizeof esc);
                put(out, cap, " data=\"%s\"", esc);
            }
        }
        break;
    }
    case 2: /* open */
        dec_cstr(out, cap, pid, "path", a[0]);
        fmt_open_flags(fbuf, sizeof fbuf, a[1]);
        put(out, cap, " flags=0x%lx(%s) mode=0%lo", a[1], fbuf, a[2]);
        break;
    case 3: /* close */
        put(out, cap, " fd=%ld", as_int(a[0]));
        break;
    case 4: /* stat */
        dec_cstr(out, cap, pid, "path", a[0]);
        put(out, cap, " statbuf=0x%lx", a[1]);
        break;
    case 5: /* fstat */
        put(out, cap, " fd=%ld statbuf=0x%lx", as_int(a[0]), a[1]);
        break;
    case 6: /* lstat */
        dec_cstr(out, cap, pid, "path", a[0]);
        put(out, cap, " statbuf=0x%lx", a[1]);
        break;
    case 8: /* lseek */
        put(out, cap, " fd=%ld off=%ld whence=%ld", as_int(a[0]), (long)a[1],
            as_int(a[2]));
        break;
    case 9: /* mmap */
        fmt_flags(fbuf, sizeof fbuf, a[2],
                  (const struct flag_desc[]) {
                      {0x01, "PROT_READ"}, {0x02, "PROT_WRITE"},
                      {0x04, "PROT_EXEC"}, {0x08, "PROT_SEM"},
                      {0x01000000UL, "PROT_GROWSDOWN"},
                      {0x02000000UL, "PROT_GROWSUP"}, {0, NULL}
                  }, "PROT_NONE");
        put(out, cap, " addr=0x%lx len=0x%lx prot=0x%lx(%s) flags=0x%lx(",
            a[0], a[1], a[2], fbuf, a[3]);
        fmt_mmap_flags(tmp, sizeof tmp, a[3]);
        put(out, cap, "%s) fd=%ld off=0x%lx", tmp, as_int(a[4]), a[5]);
        break;
    case 10: /* mprotect */
        fmt_flags(fbuf, sizeof fbuf, a[2],
                  (const struct flag_desc[]) {
                      {0x01, "PROT_READ"}, {0x02, "PROT_WRITE"},
                      {0x04, "PROT_EXEC"}, {0x08, "PROT_SEM"},
                      {0, NULL}
                  }, "PROT_NONE");
        put(out, cap, " addr=0x%lx len=0x%lx prot=0x%lx(%s)",
            a[0], a[1], a[2], fbuf);
        break;
    case 11: /* munmap */
        put(out, cap, " addr=0x%lx len=0x%lx", a[0], a[1]);
        break;
    case 12: /* brk */
        put(out, cap, " addr=0x%lx", a[0]);
        break;
    case 13: /* rt_sigaction */
        put(out, cap, " sig=%ld(%s) act=0x%lx oldact=0x%lx",
            as_int(a[0]), signal_name(as_int(a[0])), a[1], a[2]);
        dec_sigaction(out, cap, pid, a[1], a[3]);
        break;
    case 14: { /* rt_sigprocmask */
        static const char *const how_names[] = {
            "SIG_BLOCK", "SIG_UNBLOCK", "SIG_SETMASK"
        };
        unsigned long mask = 0;
        put(out, cap, " how=%ld(%s)", as_int(a[0]),
            (a[0] < 3) ? how_names[a[0]] : "?");
        if (a[1] && mem_read(pid, a[1], &mask, sizeof mask) == 0)
            put(out, cap, " set=0x%lx", mask);
        else
            put(out, cap, " set=0x%lx", a[1]);
        put(out, cap, " oldset=0x%lx sigsetsize=%lu", a[2], a[3]);
        break;
    }
    case 16: /* ioctl */
        put(out, cap, " fd=%ld req=0x%lx arg=0x%lx", as_int(a[0]), a[1], a[2]);
        break;
    case 17: /* pread64 */
        put(out, cap, " fd=%ld count=%lu off=%ld", as_int(a[0]), a[2], (long)a[3]);
        break;
    case 19: /* readv */
    case 20: /* writev */
        put(out, cap, " fd=%ld iovcnt=%lu", as_int(a[0]), a[2]);
        break;
    case 21: { /* access */
        fmt_access_mode(fbuf, sizeof fbuf, a[1]);
        dec_cstr(out, cap, pid, "path", a[0]);
        put(out, cap, " mode=%s", fbuf);
        break;
    }
    case 22: /* pipe */
        put(out, cap, " pipefd=0x%lx", a[0]);
        break;
    case 32: /* dup */
        put(out, cap, " oldfd=%ld", as_int(a[0]));
        break;
    case 33: /* dup2 */
        put(out, cap, " oldfd=%ld newfd=%ld", as_int(a[0]), as_int(a[1]));
        break;
    case 35: /* nanosleep */
        put(out, cap, " req=0x%lx rem=0x%lx", a[0], a[1]);
        break;
    case 56: /* clone */
        dec_clone_flags(fbuf, sizeof fbuf, a[0]);
        put(out, cap, " flags=0x%lx(%s) stack=0x%lx ptid=0x%lx ctid=0x%lx tls=0x%lx",
            a[0], fbuf, a[1], a[2], a[3], a[4]);
        break;
    case 59: /* execve */
        dec_cstr(out, cap, pid, "path", a[0]);
        dec_argv(out, cap, pid, a[1]);
        break;
    case 60: /* exit */
    case 231: /* exit_group */
        put(out, cap, " status=%ld", as_int(a[0]));
        break;
    case 61: /* wait4 */
        put(out, cap, " pid=%ld status=0x%lx options=0x%lx rusage=0x%lx",
            as_int(a[0]), a[1], a[2], a[3]);
        break;
    case 63: /* uname */
        put(out, cap, " buf=0x%lx", a[0]);
        break;
    case 72: /* fcntl */
        put(out, cap, " fd=%ld cmd=%ld arg=0x%lx", as_int(a[0]), as_int(a[1]), a[2]);
        break;
    case 79: /* getcwd */
        put(out, cap, " buf=0x%lx size=%lu", a[0], a[1]);
        break;
    case 80: /* chdir */
        dec_cstr(out, cap, pid, "path", a[0]);
        break;
    case 89: /* readlink */
        dec_cstr(out, cap, pid, "path", a[0]);
        put(out, cap, " bufsize=%lu", a[2]);
        break;
    case 131: /* sigaltstack */
        put(out, cap, " ss=0x%lx oldss=0x%lx", a[0], a[1]);
        break;
    case 157: /* prctl */
        put(out, cap, " option=%ld(%s)", as_int(a[0]),
            prctl_name(a[0]) ? prctl_name(a[0]) : "?");
        put(out, cap, " arg2=0x%lx arg3=0x%lx arg4=0x%lx arg5=0x%lx",
            a[1], a[2], a[3], a[4]);
        break;
    case 158: /* arch_prctl */
        put(out, cap, " code=0x%lx(%s) addr=0x%lx", a[0],
            arch_prctl_name(a[0]) ? arch_prctl_name(a[0]) : "?", a[1]);
        break;
    case 160: /* setrlimit */
        put(out, cap, " resource=%ld rlim=0x%lx", as_int(a[0]), a[1]);
        break;
    case 186: /* gettid */
        break;
    case 202: /* futex */
        put(out, cap, " uaddr=0x%lx op=0x%lx(", a[0], a[1]);
        dec_futex_op(fbuf, sizeof fbuf, a[1]);
        put(out, cap, "%s) val=0x%lx", fbuf, a[2]);
        if (a[3])
            put(out, cap, " timeout=0x%lx", a[3]);
        break;
    case 204: /* sched_getaffinity */
        put(out, cap, " pid=%ld len=%lu mask=0x%lx", as_int(a[0]), a[1], a[2]);
        break;
    case 217: /* getdents64 */
        put(out, cap, " fd=%ld count=%lu", as_int(a[0]), a[2]);
        break;
    case 218: /* set_tid_address */
        put(out, cap, " tidptr=0x%lx", a[0]);
        break;
    case 228: /* clock_gettime */
        put(out, cap, " clockid=%ld(%s) tp=0x%lx", as_int(a[0]),
            clock_name(as_int(a[0])) ? clock_name(as_int(a[0])) : "?", a[1]);
        break;
    case 230: /* clock_nanosleep */
        put(out, cap, " clockid=%ld(%s) flags=0x%lx req=0x%lx", as_int(a[0]),
            clock_name(as_int(a[0])) ? clock_name(as_int(a[0])) : "?", a[1], a[2]);
        break;
    case 232: /* epoll_wait */
        put(out, cap, " epfd=%ld maxevents=%ld timeout=%ld", as_int(a[0]),
            as_int(a[2]), as_int(a[3]));
        break;
    case 233: /* epoll_ctl */
        put(out, cap, " epfd=%ld op=%ld fd=%ld event=0x%lx", as_int(a[0]),
            as_int(a[1]), as_int(a[2]), a[3]);
        break;
    case 234: /* tgkill */
        put(out, cap, " tgid=%ld tid=%ld sig=%ld(%s)", as_int(a[0]), as_int(a[1]),
            as_int(a[2]), signal_name(as_int(a[2])));
        break;
    case 257: /* openat */
        put_dirfd(out, cap, as_int(a[0]));
        dec_cstr(out, cap, pid, "path", a[1]);
        fmt_open_flags(fbuf, sizeof fbuf, a[2]);
        put(out, cap, " flags=0x%lx(%s) mode=0%lo", a[2], fbuf, a[3]);
        break;
    case 262: /* newfstatat */
        put_dirfd(out, cap, as_int(a[0]));
        dec_cstr(out, cap, pid, "path", a[1]);
        put(out, cap, " flags=0x%lx statbuf=0x%lx", a[2], a[3]);
        break;
    case 263: /* unlinkat */
        put_dirfd(out, cap, as_int(a[0]));
        dec_cstr(out, cap, pid, "path", a[1]);
        put(out, cap, " flags=0x%lx", a[2]);
        break;
    case 267: /* readlinkat */
        put_dirfd(out, cap, as_int(a[0]));
        dec_cstr(out, cap, pid, "path", a[1]);
        put(out, cap, " bufsize=%lu", a[3]);
        break;
    case 269: /* faccessat */
        put_dirfd(out, cap, as_int(a[0]));
        dec_cstr(out, cap, pid, "path", a[1]);
        fmt_access_mode(fbuf, sizeof fbuf, a[2]);
        put(out, cap, " mode=%s", fbuf);
        break;
    case 273: /* set_robust_list */
        put(out, cap, " head=0x%lx len=%lu", a[0], a[1]);
        break;
    case 292: /* dup3 */
        put(out, cap, " oldfd=%ld newfd=%ld flags=0x%lx", as_int(a[0]),
            as_int(a[1]), a[2]);
        break;
    case 302: /* prlimit64 */
        put(out, cap, " pid=%ld resource=%ld new_limit=0x%lx old_limit=0x%lx",
            as_int(a[0]), as_int(a[1]), a[2], a[3]);
        break;
    case 318: /* getrandom */
        put(out, cap, " buf=0x%lx buflen=%lu flags=0x%lx", a[0], a[1], a[2]);
        break;
    case 322: /* execveat */
        put_dirfd(out, cap, as_int(a[0]));
        dec_cstr(out, cap, pid, "path", a[1]);
        dec_argv(out, cap, pid, a[2]);
        put(out, cap, " flags=0x%lx", a[3]);
        break;
    case 332: /* statx */
        put_dirfd(out, cap, as_int(a[0]));
        dec_cstr(out, cap, pid, "path", a[1]);
        put(out, cap, " flags=0x%lx mask=0x%lx statxbuf=0x%lx",
            a[2], a[3], a[4]);
        break;
    case 334: /* rseq */
        put(out, cap, " rseq=0x%lx len=%lu sig=%ld", a[0], a[1], as_int(a[2]));
        break;
    case 435: /* clone3 */
        put(out, cap, " args=0x%lx size=%lu", a[0], a[1]);
        break;
    default:
        break;
    }
}

/* ------------------------------------------------------------------ */
/* Reporting. */

static void note_count(long nr)
{
    if (nr < 0 || (unsigned long)nr >= sizeof g_counts / sizeof g_counts[0])
        return;
    if (g_counts[nr] == 0 && g_nseen < (int)(sizeof g_seen / sizeof g_seen[0]))
        g_seen[g_nseen++] = nr;
    g_counts[nr]++;
}

static void print_entry(pid_t pid, const struct user_regs_struct *r, long nr)
{
    unsigned long a[6];
    char dec[2048];

    a[0] = (unsigned long)r->rdi;
    a[1] = (unsigned long)r->rsi;
    a[2] = (unsigned long)r->rdx;
    a[3] = (unsigned long)r->r10;
    a[4] = (unsigned long)r->r8;
    a[5] = (unsigned long)r->r9;

    dec[0] = 0;
    if (!g_raw)
        decode_args(dec, sizeof dec, pid, nr, a);

    fprintf(g_out, "ENTRY %6ld nr=%3ld %-22s rdi=0x%016lx rsi=0x%016lx "
                   "rdx=0x%016lx r10=0x%016lx r8=0x%016lx r9=0x%016lx%s\n",
            g_entries, nr, syscall_name(nr),
            a[0], a[1], a[2], a[3], a[4], a[5], dec);
}

static const char *errno_name(int e)
{
#if defined(__GLIBC__) && defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 32)
    return strerrorname_np(e);
#endif
#endif
    (void)e;
    return NULL;
}

static void print_exit(long nr, long ret)
{
    char errbuf[64];
    char hexbuf[40];

    errbuf[0] = 0;
    hexbuf[0] = 0;
    if (ret < 0 && ret > -4096) {
        const char *en = errno_name((int)-ret);
        if (en)
            snprintf(errbuf, sizeof errbuf, " (%s)", en);
    } else if (ret > 0xffff) {
        snprintf(hexbuf, sizeof hexbuf, " (0x%lx)", (unsigned long)ret);
    }
    fprintf(g_out, "EXIT  %6ld nr=%3ld %-22s ret=%ld%s%s\n",
            g_exit_stops, nr, syscall_name(nr), ret, hexbuf, errbuf);
}

static void print_summary(int exited, int exit_code, int signaled, int term_sig)
{
    int i, j;

    fprintf(stderr, "[SUMMARY] entries=%ld exit_stops=%ld syscall_info=%s "
                    "detached=%d\n",
            g_entries, g_exit_stops, g_gsi_ok ? "ok" : "fallback",
            g_detached ? 1 : 0);
    if (exited)
        fprintf(stderr, "[SUMMARY] child_exit_code=%d\n", exit_code);
    else if (signaled)
        fprintf(stderr, "[SUMMARY] child_killed_by=%d(%s)\n", term_sig,
                signal_name(term_sig));
    else
        fprintf(stderr, "[SUMMARY] child_exit_code=unknown\n");

    fprintf(stderr, "[SUMMARY] syscall_entry_counts (descending):\n");
    for (i = 0; i < g_nseen; i++) {
        for (j = i + 1; j < g_nseen; j++) {
            if (g_counts[g_seen[j]] > g_counts[g_seen[i]]) {
                long t = g_seen[i];
                g_seen[i] = g_seen[j];
                g_seen[j] = t;
            }
        }
    }
    for (i = 0; i < g_nseen; i++)
        fprintf(stderr, "[SUMMARY]   %-24s %ld\n", syscall_name(g_seen[i]),
                g_counts[g_seen[i]]);
}

/* ------------------------------------------------------------------ */
/* CLI + main tracing loop. */

/* Resolve a syscall name from the table above, -1 if unknown. */
static int syscall_number_by_name(const char *name)
{
    size_t k;

    for (k = 0; k < SYSCALL_NAME_COUNT; k++) {
        if (g_syscall_names[k] && strcmp(g_syscall_names[k], name) == 0)
            return (int)k;
    }
    return -1;
}

/* Parse a comma-separated list of syscall names/numbers into g_deny[]. */
static int parse_deny_list(const char *spec)
{
    char *copy = strdup(spec);
    char *tok, *save = NULL;
    int ok = 0;

    if (!copy)
        return -1;
    for (tok = strtok_r(copy, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        int nr = -1;
        char *end = NULL;
        long v;

        while (*tok == ' ')
            tok++;
        if (strcmp(tok, "mmap_fixed") == 0) {
            g_deny_mmap_fixed = true;
            ok++;
            continue;
        }
        v = strtol(tok, &end, 0);
        if (end && *end == 0)
            nr = (int)v;
        else
            nr = syscall_number_by_name(tok);
        if (nr < 0 || nr > 1023) {
            fprintf(stderr, "syscall_trace: --deny: unknown syscall '%s'\n", tok);
            continue;
        }
        if (g_ndenials < (int)(sizeof g_deny / sizeof g_deny[0]))
            g_deny[g_ndenials++] = (unsigned int)nr;
        ok++;
    }
    free(copy);
    return ok;
}

/* Install a seccomp filter that turns the --deny syscalls into -ENOSYS.
 * No privileges required: PR_SET_NO_NEW_PRIVS + SECCOMP_MODE_FILTER. */
static int install_deny_filter(void)
{
    struct sock_filter filter[6 + 2 * 128 + 8];
    struct sock_fprog prog;
    int n = 0;
    int k;

    filter[n++] = (struct sock_filter)BPF_STMT(
        BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch));
    filter[n++] = (struct sock_filter)BPF_JUMP(
        BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0);
    filter[n++] = (struct sock_filter)BPF_STMT(
        BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS);
    filter[n++] = (struct sock_filter)BPF_STMT(
        BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr));
    for (k = 0; k < g_ndenials; k++) {
        filter[n++] = (struct sock_filter)BPF_JUMP(
            BPF_JMP | BPF_JEQ | BPF_K, g_deny[k], 0, 1);
        filter[n++] = (struct sock_filter)BPF_STMT(
            BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (ENOSYS & SECCOMP_RET_DATA));
    }
    if (g_deny_mmap_fixed) {
        /* nr == 9 (mmap) && (flags & MAP_FIXED) -> -ENOMEM, else allow. */
        filter[n++] = (struct sock_filter)BPF_JUMP(
            BPF_JMP | BPF_JEQ | BPF_K, 9, 0, 5);
        filter[n++] = (struct sock_filter)BPF_STMT(
            BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[3]));
        filter[n++] = (struct sock_filter)BPF_STMT(BPF_ALU | BPF_AND | BPF_K,
                                                   0x10);
        filter[n++] = (struct sock_filter)BPF_JUMP(
            BPF_JMP | BPF_JEQ | BPF_K, 0, 1, 0);
        filter[n++] = (struct sock_filter)BPF_STMT(
            BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (ENOMEM & SECCOMP_RET_DATA));
        filter[n++] = (struct sock_filter)BPF_STMT(
            BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    }
    filter[n++] = (struct sock_filter)BPF_STMT(
        BPF_RET | BPF_K, SECCOMP_RET_ALLOW);

    prog.len = (unsigned short)n;
    prog.filter = filter;
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        fprintf(stderr, "syscall_trace: PR_SET_NO_NEW_PRIVS: %s\n",
                strerror(errno));
        return -1;
    }
    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) != 0) {
        fprintf(stderr, "syscall_trace: PR_SET_SECCOMP: %s\n", strerror(errno));
        return -1;
    }
    return 0;
}

static void usage(const char *argv0)
{
    fprintf(stderr,
        "usage: %s [options] -- PROGRAM [ARGS...]\n"
        "\n"
        "Self-contained x86-64 Linux ptrace syscall tracer (RudyOS ABI work).\n"
        "\n"
        "options:\n"
        "  --max N      stop tracing after N syscall entries, then detach and\n"
        "               let PROGRAM run to completion untraced\n"
        "  --out FILE   write trace lines to FILE instead of stdout\n"
        "  --raw        no argument decoding (pure register dump)\n"
        "  --deny LIST  run PROGRAM under a seccomp filter that makes the\n"
        "               comma-separated syscalls (names or numbers) return\n"
        "               -ENOSYS; used to probe which syscalls are really needed.\n"
        "               The token mmap_fixed instead fails only\n"
        "               mmap(... MAP_FIXED ...) calls with -ENOMEM.\n"
        "  -h, --help   show this help\n"
        "\n"
        "examples:\n"
        "  %s --out /tmp/trace.txt -- /path/to/busybox echo hello\n"
        "  %s --deny ioctl,madvise -- /path/to/busybox uname -a\n",
        argv0, argv0, argv0);
}

int main(int argc, char **argv)
{
    const char *prog = NULL;
    const char *out_path = NULL;
    pid_t pid;
    int status;
    int i;
    long exit_code = 0;
    int exited = 0, signaled = 0, term_sig = 0;
    bool expect_entry = true;   /* fallback classifier only */
    long last_nr = 0;

    g_out = stdout;

    for (i = 1; i < argc; i++) {
        const char *arg = argv[i];

        if (strcmp(arg, "--") == 0) {
            i++;
            break;
        } else if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else if (strcmp(arg, "--max") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "syscall_trace: --max needs a number\n");
                return 2;
            }
            g_max = strtol(argv[i], NULL, 0);
            if (g_max < 0) {
                fprintf(stderr, "syscall_trace: --max must be >= 0\n");
                return 2;
            }
        } else if (strcmp(arg, "--out") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "syscall_trace: --out needs a file name\n");
                return 2;
            }
            out_path = argv[i];
        } else if (strcmp(arg, "--raw") == 0) {
            g_raw = true;
        } else if (strcmp(arg, "--deny") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "syscall_trace: --deny needs a list\n");
                return 2;
            }
            if (parse_deny_list(argv[i]) <= 0) {
                fprintf(stderr, "syscall_trace: --deny: empty list\n");
                return 2;
            }
        } else if (arg[0] == '-' && arg[1] != 0) {
            fprintf(stderr, "syscall_trace: unknown option '%s'\n", arg);
            usage(argv[0]);
            return 2;
        } else {
            break;
        }
    }
    if (i < argc) {
        prog = argv[i];
    } else {
        fprintf(stderr, "syscall_trace: no program specified\n");
        usage(argv[0]);
        return 2;
    }

    if (out_path) {
        g_out = fopen(out_path, "w");
        if (!g_out) {
            fprintf(stderr, "syscall_trace: cannot open '%s': %s\n",
                    out_path, strerror(errno));
            return 2;
        }
    }
    setvbuf(g_out, NULL, _IOLBF, 0);

    pid = fork();
    if (pid < 0) {
        fprintf(stderr, "syscall_trace: fork: %s\n", strerror(errno));
        return 2;
    }
    if (pid == 0) {
        /* Child: ask to be traced, stop so the parent can set options. */
        ptrace(PTRACE_TRACEME, 0, NULL, NULL);
        raise(SIGSTOP);
        if ((g_ndenials || g_deny_mmap_fixed) && install_deny_filter() != 0)
            _exit(126);
        execvp(prog, &argv[i]);
        /* If exec fails, report to our stderr and exit with a distinct code. */
        fprintf(stderr, "syscall_trace: execvp(%s): %s\n", prog, strerror(errno));
        _exit(127);
    }

    /* Parent: wait for the initial SIGSTOP, then configure ptrace. */
    if (waitpid(pid, &status, 0) < 0) {
        fprintf(stderr, "syscall_trace: waitpid: %s\n", strerror(errno));
        return 2;
    }
    if (!WIFSTOPPED(status)) {
        fprintf(stderr, "syscall_trace: child did not stop for tracing\n");
        return 2;
    }

    if (ptrace(PTRACE_SETOPTIONS, pid, NULL,
               (void *)(uintptr_t)(PTRACE_O_TRACESYSGOOD |
                                   PTRACE_O_TRACEEXEC |
                                   PTRACE_O_EXITKILL)) < 0) {
        /* Older kernels: retry without EXITKILL. */
        if (ptrace(PTRACE_SETOPTIONS, pid, NULL,
                   (void *)(uintptr_t)(PTRACE_O_TRACESYSGOOD |
                                       PTRACE_O_TRACEEXEC)) < 0) {
            fprintf(stderr, "syscall_trace: PTRACE_SETOPTIONS: %s\n",
                    strerror(errno));
            return 2;
        }
    }

    /* Resume the child; from here on every stop is reported by waitpid(). */
    if (ptrace(PTRACE_SYSCALL, pid, NULL, NULL) < 0) {
        fprintf(stderr, "syscall_trace: PTRACE_SYSCALL: %s\n", strerror(errno));
        return 2;
    }

    for (;;) {
        pid_t w;
        int sig, event;

        do {
            w = waitpid(pid, &status, __WALL);
        } while (w < 0 && errno == EINTR);
        if (w < 0) {
            fprintf(stderr, "syscall_trace: waitpid: %s\n", strerror(errno));
            break;
        }
        if (WIFEXITED(status)) {
            exited = 1;
            exit_code = WEXITSTATUS(status);
            break;
        }
        if (WIFSIGNALED(status)) {
            signaled = 1;
            term_sig = WTERMSIG(status);
            break;
        }
        if (!WIFSTOPPED(status))
            continue;

        sig = WSTOPSIG(status);
        event = status >> 16;

        if (sig == (SIGTRAP | 0x80)) {
            /* Syscall stop: classify entry vs exit. */
            struct user_regs_struct regs;
            struct tracer_syscall_info info;
            long nr;
            int op = 0;
            long gsi_ret = 0;

            if (ptrace(PTRACE_GETREGS, pid, NULL, &regs) < 0) {
                fprintf(stderr, "syscall_trace: PTRACE_GETREGS: %s\n",
                        strerror(errno));
                break;
            }
            nr = (long)regs.orig_rax;

            if (g_gsi_ok) {
                memset(&info, 0, sizeof info);
                errno = 0;
                if (ptrace((enum __ptrace_request)TRACE_REQ_GET_SYSCALL_INFO,
                           pid, (void *)(uintptr_t)sizeof info, &info) < 0) {
                    g_gsi_ok = false;
                } else {
                    if (info.op == TRACE_SYSCALL_INFO_ENTRY)
                        op = 1;
                    else if (info.op == TRACE_SYSCALL_INFO_EXIT) {
                        op = 2;
                        gsi_ret = (long)info.u.exit.rval;
                    }
                }
            }
            if (op == 0)
                op = expect_entry ? 1 : 2;

            if (op == 1) {
                g_entries++;
                note_count(nr);
                print_entry(pid, &regs, nr);
                last_nr = nr;
                g_last_was_execve = (nr == 59);
                expect_entry = false;
                if (g_max > 0 && g_entries >= g_max) {
                    /* Stop tracing; let the program finish untraced. */
                    if (ptrace(PTRACE_DETACH, pid, NULL, NULL) < 0) {
                        fprintf(stderr, "syscall_trace: PTRACE_DETACH: %s\n",
                                strerror(errno));
                    }
                    g_detached = true;
                    break;
                }
            } else {
                long ret = g_gsi_ok ? gsi_ret : (long)regs.rax;

                g_exit_stops++;
                print_exit(nr, ret);
                g_last_was_execve = false;
                expect_entry = true;
            }

            if (ptrace(PTRACE_SYSCALL, pid, NULL, NULL) < 0) {
                fprintf(stderr, "syscall_trace: PTRACE_SYSCALL: %s\n",
                        strerror(errno));
                break;
            }
        } else if (sig == SIGTRAP) {
            /* PTRACE_EVENT_EXEC or the classic post-exec SIGTRAP: suppress. */
            if (event == PTRACE_EVENT_EXEC && g_last_was_execve) {
                fprintf(g_out, "EVENT %6ld PTRACE_EVENT_EXEC "
                               "(execve image installed)\n", g_exit_stops);
                g_last_was_execve = false;
                expect_entry = true;
            }
            if (ptrace(PTRACE_SYSCALL, pid, NULL, NULL) < 0) {
                fprintf(stderr, "syscall_trace: PTRACE_SYSCALL: %s\n",
                        strerror(errno));
                break;
            }
        } else {
            /* Deliver real signals to the tracee (none expected here). */
            if (ptrace(PTRACE_SYSCALL, pid, NULL, (void *)(uintptr_t)sig) < 0) {
                fprintf(stderr, "syscall_trace: PTRACE_SYSCALL(sig): %s\n",
                        strerror(errno));
                break;
            }
        }
    }

    if (g_detached) {
        /* Reap the now-untraced child so we still report its exit status. */
        do {
            if (waitpid(pid, &status, 0) == pid)
                break;
        } while (errno == EINTR);
        if (WIFEXITED(status)) {
            exited = 1;
            exit_code = WEXITSTATUS(status);
        } else if (WIFSIGNALED(status)) {
            signaled = 1;
            term_sig = WTERMSIG(status);
        }
    }

    (void)last_nr;
    print_summary(exited, (int)exit_code, signaled, term_sig);
    if (g_out != stdout)
        fclose(g_out);

    if (!exited && !signaled)
        return 3;
    return exited ? (int)exit_code : 128 + term_sig;
}
