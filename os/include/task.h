/* RudyOS v0.4 task layer: processes, scheduler, per-task state.
 *
 * Cooperative round-robin scheduling with private kernel stacks. Every user
 * process has its own address space (cr3), its own file-descriptor table and
 * its own heap/mmap cursors. fork/clone copy or share the address space,
 * execve replaces it, wait4/pipes block the caller and wake it on an event.
 */
#ifndef TASK_H
#define TASK_H

#include "rudyos.h"
#include "signal.h"

#define MAX_TASKS        8
#define TASK_STACK_SIZE  16384
#define TASK_NAME_LEN    16
#define TASK_MAX_FDS     16
#define TASK_FD_PATH_LEN 32

typedef enum {
    TASK_FREE = 0,
    TASK_READY,
    TASK_RUNNING,
    TASK_BLOCKED,
    TASK_ZOMBIE
} TaskState;

/* Descriptor kinds. Slot index == user fd number. */
#define FD_FREE   0
#define FD_STDIO  1
#define FD_RAMFS  2
#define FD_PIPE_R 3
#define FD_PIPE_W 4
#define FD_RFS    5
#define FD_EXT2   6
#define FD_FAT    7
#define FD_PROC   8     /* /proc virtual file */
#define FD_SOCK   9     /* AF_UNIX socketpair endpoint */
#define FD_DEV    10    /* /dev/null (0), /dev/zero (1), /dev/tty (2) */
#define FD_EVENT  11    /* eventfd counter (f->pos holds the count) */
#define FD_TIMER  12    /* timerfd: pos=next expiry ms, size=interval ms */
#define FD_SIGFD  13    /* signalfd: size = signal mask */
#define FD_SOCK   9     /* AF_UNIX socketpair endpoint */
#define FD_SOCK   9     /* AF_UNIX socketpair endpoint */
#define FD_FAT    7

typedef struct {
    u8  kind;
    i16 idx;        /* ramfs fd for FD_RAMFS, pipe id for FD_PIPE_* */
    u64 pos;        /* read offset for ramfs files */
    i32 size;       /* FAT files: cached byte size */
    char path[TASK_FD_PATH_LEN];
} Fd;

/* Blocking conditions for TASK_BLOCKED. */
#define WAIT_NONE       0
#define WAIT_CHILD      1   /* arg = child pid, -1 = any */
#define WAIT_PIPE_READ  2   /* arg = pipe id */
#define WAIT_PIPE_WRITE 3   /* arg = pipe id */
#define WAIT_FUTEX      4   /* arg = futex waiter slot */

typedef void (*TaskFn)(void *arg);

typedef struct Task {
    u64 saved_rsp;              /* kernel RSP while switched out */
    u64 kstack_top;             /* top of this task's 16 KiB kernel stack */
    u64 cr3;                    /* address space (0 = kernel identity map) */
    u64 user_entry;             /* ring-3 entry point for user tasks */
    u64 user_rsp;               /* ring-3 initial stack pointer */
    u64 user_rax;               /* RAX the task starts with (fork child = 0) */
    u64 user_regs[6];           /* rbx,rbp,r12..r15 inherited across fork */
    u64 brk;                    /* per-process heap break (sys_brk state) */
    u64 brk_base;               /* first heap page: right after the image */
    u64 brk_limit;              /* end of the heap window (frame pool base) */
    u64 mmap_next;              /* per-process mmap cursor */
    u64 fs_base;                /* MSR FS base (musl TLS) for this task */
    u64 first_ms;               /* watchdog start for this process */
    u64 frames[16];             /* 2 MiB user frames owned by this process */
    int nframes;
    TaskState state;
    int pid;
    int ppid;
    int exit_code;
    int is_user;
    int cr3_shared;             /* vfork/clone(CLONE_VM): do not free cr3 */
    Fd  fds[TASK_MAX_FDS];
    int wait_kind;              /* WAIT_* while TASK_BLOCKED */
    int wait_arg;
    SigState sig;               /* v0.5: handlers, pending and blocked masks */
    char name[TASK_NAME_LEN];
    char cwd[TASK_FD_PATH_LEN];  /* current working directory, "/" by default */
    TaskFn fn;
    void *arg;
} Task;

void    task_init(void);
Task   *task_current(void);
Task   *task_get(int pid);
Task   *task_at(int idx);       /* 0 <= idx < MAX_TASKS, or NULL when free */
Task   *task_child_zombie(int ppid, int target);
int     task_child_exists(int ppid, int target);
u64     task_cpu_fs_base(void);
Task   *task_find_by_name(const char *name);
Task   *task_create(const char *name, TaskFn fn, void *arg);
void    task_yield(void);
void    task_exit(void) __attribute__((noreturn));
void    task_exit_code(int code) __attribute__((noreturn));
void    task_block(int kind, int arg);
void    task_wake_pipe(int pipe_id, int kind);
void    task_wake_futex(int slot);
void    task_reap(Task *t);
int     task_count(void);
int     task_selftest(void);
void    task_dump(void);

/* Assembly context switch (sched.S): saves callee-saved regs of the current
 * task into *old_rsp and resumes at new_rsp. */
void task_switch(u64 *old_rsp, u64 new_rsp);

#endif
