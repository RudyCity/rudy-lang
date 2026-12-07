/* RudyOS v0.4 task layer: kernel tasks, scheduler, per-task state.
 *
 * Phase A (this file) implements cooperative round-robin scheduling of kernel
 * tasks with private kernel stacks.  Ring-3 processes (own CR3, fork/execve,
 * pipes) build on the same Task slots; the cr3/fd/wait fields are present but
 * unused until the paging and syscall work lands.  See docs/V0.4-PLAN.md. */
#ifndef TASK_H
#define TASK_H

#include "rudyos.h"

#define MAX_TASKS        8
#define TASK_STACK_SIZE  16384
#define TASK_NAME_LEN    16

typedef enum {
    TASK_FREE = 0,
    TASK_READY,
    TASK_RUNNING,
    TASK_BLOCKED,
    TASK_ZOMBIE
} TaskState;

typedef void (*TaskFn)(void *arg);

typedef struct Task {
    u64 saved_rsp;              /* kernel RSP while switched out */
    u64 kstack_top;             /* top of this task's 16 KiB kernel stack */
    u64 cr3;                    /* v0.4 address space (0 = kernel identity) */
    u64 user_entry;             /* ring-3 entry point for user tasks */
    u64 user_rsp;               /* ring-3 initial stack pointer */
    u64 brk;                    /* per-process heap break (sys_brk state) */
    u64 mmap_next;              /* per-process mmap cursor */
    u64 first_ms;               /* watchdog start for this process */
    u64 frames[16];             /* 2 MiB user frames owned by this process */
    int nframes;
    TaskState state;
    int pid;
    int ppid;
    int exit_code;
    int is_user;
    int fd[16];                 /* -1 = closed; wired up with the pipe work */
    int waiting_on;             /* child pid for wait4, or -1 */
    char name[TASK_NAME_LEN];
    TaskFn fn;
    void *arg;
} Task;

void    task_init(void);
Task   *task_current(void);
Task   *task_get(int pid);
Task   *task_find_by_name(const char *name);
Task   *task_create(const char *name, TaskFn fn, void *arg);
void    task_yield(void);
void    task_exit(void) __attribute__((noreturn));
void    task_exit_code(int code) __attribute__((noreturn));
void    task_block_wait(int pid);
void    task_reap(Task *t);
int     task_count(void);
int     task_selftest(void);
void    task_dump(void);

/* Assembly context switch (sched.S): saves callee-saved regs of the current
 * task into *old_rsp and resumes at new_rsp. */
void task_switch(u64 *old_rsp, u64 new_rsp);

#endif
