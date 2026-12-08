/* RudyOS v0.4 task scheduler (phase A: cooperative round-robin).
 *
 * Each task owns a private 16 KiB kernel stack in a NOLOAD arena at 2 MiB.
 * task_switch() (sched.S) saves the callee-saved registers and RSP of the
 * current task and returns into the next one; a fresh task's stack is crafted
 * so its first return lands in task_bootstrap().  Phase B (ring-3 processes,
 * per-task CR3, fork/execve/wait4, pipes) builds on the same Task slots.
 */
#include "rudyos.h"
#include "task.h"
#include "paging.h"
#include "proc.h"

/* NOLOAD arena declared in kernel/linker.ld; zeroed by task_init(). */
static u8 g_stacks[MAX_TASKS][TASK_STACK_SIZE]
    __attribute__((section(".task_stacks"), aligned(16)));

/* Kept out of the low BSS on purpose: something in this workspace still
 * writes the 0xA0000..0xBFFFF legacy VGA aperture, which overlapped the
 * old address of this table. */
static Task g_tasks[MAX_TASKS] __attribute__((section(".kernel_data")));
static Task *g_current;
static int g_next_pid = 1;

static int task_index(const Task *t)
{
    return (int)(t - g_tasks);
}

static Task *pick_next(void)
{
    int cur = g_current ? task_index(g_current) : -1;
    int step;
    for (step = 1; step <= MAX_TASKS; step++) {
        int i = (cur + step + MAX_TASKS) % MAX_TASKS;
        if (g_tasks[i].state == TASK_READY) return &g_tasks[i];
    }
    return NULL;
}

static __attribute__((noreturn)) void task_bootstrap(void)
{
    Task *t = g_current;
    TaskFn fn = t ? t->fn : NULL;
    void *arg = t ? t->arg : NULL;
    if (fn) fn(arg);
    task_exit();
    for (;;) __asm__ volatile("hlt");
}

void task_init(void)
{
    int i, f;
    memset(g_tasks, 0, sizeof(g_tasks));
    memset(g_stacks, 0, sizeof(g_stacks));
    for (i = 0; i < MAX_TASKS; i++) {
        g_tasks[i].state = TASK_FREE;
        g_tasks[i].wait_kind = WAIT_NONE;
        g_tasks[i].wait_arg = 0;
        g_tasks[i].cr3 = 0;
        for (f = 0; f < TASK_MAX_FDS; f++) g_tasks[i].fds[f].kind = FD_FREE;
    }
    g_current = &g_tasks[0];
    g_current->state = TASK_RUNNING;
    g_current->pid = 1;
    g_current->ppid = 0;
    g_current->kstack_top = (u64)(usize)(g_stacks[0] + TASK_STACK_SIZE);
    strncpy(g_current->name, "kinit", TASK_NAME_LEN - 1);
    g_next_pid = 2;
    kprintf("[sched] task 1 'kinit' running (max %d tasks, %d KiB stacks)\n",
            MAX_TASKS, TASK_STACK_SIZE / 1024);
}

Task *task_current(void) { return g_current; }

Task *task_create(const char *name, TaskFn fn, void *arg)
{
    int i;
    Task *t = NULL;
    for (i = 1; i < MAX_TASKS; i++) {
        if (g_tasks[i].state == TASK_FREE) { t = &g_tasks[i]; break; }
    }
    if (t == NULL) return NULL;

    {
        int idx = task_index(t);
        u64 *sp = (u64 *)(usize)(g_stacks[idx] + TASK_STACK_SIZE);
        int r;
        /* ABI alignment: after task_switch pops six registers and `ret`s into
         * task_bootstrap, RSP must be 8 (mod 16) as for any C call target. */
        *--sp = 0;                                   /* padding */
        *--sp = (u64)(usize)&task_bootstrap;         /* return address */
        for (r = 0; r < 6; r++) *--sp = 0;           /* r15,r14,r13,r12,rbp,rbx */

        memset(t, 0, sizeof(*t));
        t->saved_rsp = (u64)(usize)sp;
        t->kstack_top = (u64)(usize)(g_stacks[idx] + TASK_STACK_SIZE);
    }
    t->state = TASK_READY;
    t->pid = g_next_pid++;
    t->cwd[0] = '/'; t->cwd[1] = 0;
    t->ppid = g_current ? g_current->pid : 0;
    t->wait_kind = WAIT_NONE;
    t->wait_arg = 0;
    t->cr3 = 0;
    for (i = 0; i < TASK_MAX_FDS; i++) t->fds[i].kind = FD_FREE;
    for (i = 0; i < 3; i++) t->fds[i].kind = FD_STDIO;   /* stdin/out/err */
    t->fn = fn;
    t->arg = arg;
    strncpy(t->name, name, TASK_NAME_LEN - 1);
    return t;
}

/* FS base lives in an MSR, so it must be saved/restored per task: musl keeps
 * errno and thread state behind %fs:0. */
#define MSR_FS_BASE_S 0xC0000100u
static inline u64 sched_rd_fs_base(void)
{
    u32 lo, hi;
    __asm__ volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(MSR_FS_BASE_S));
    return ((u64)hi << 32) | lo;
}
static inline void sched_wr_fs_base(u64 v)
{
    __asm__ volatile("wrmsr" :: "c"(MSR_FS_BASE_S), "a"((u32)v), "d"((u32)(v >> 32)));
}

/* Current CPU FS base; fork() copies it into the child. */
u64 task_cpu_fs_base(void) { return sched_rd_fs_base(); }
/* Point the CPU at the next task: its address space and its kernel stack (the
 * stack SYSCALL and ring-3 interrupts land on). Kernel tasks use the shared
 * syscall stack and the boot identity map. */
static void switch_to(Task *next)
{
    Task *cur = g_current;
    if (cur != NULL && cur->is_user) {
        cur->fs_base = sched_rd_fs_base();
    }
    if (cur != NULL && cur->is_user && cur->cr3 != 0) {
        syscall_state_save(&cur->brk, &cur->mmap_next, &cur->first_ms);
    }
    if (next->is_user && next->cr3 != 0) {
        paging_space_load(next->cr3);
        tss_set_kernel_stack(next->kstack_top);
        syscall_state_load(next->brk, next->mmap_next, next->first_ms);
        sched_wr_fs_base(next->fs_base);
    } else {
        paging_space_load(proc_kernel_cr3());
        tss_set_kernel_stack(tss_default_stack());
        syscall_state_load(0, 0, 0);
        sched_wr_fs_base(0);
        /* A kernel task can resume from inside a syscall/blocking path where
         * FMASK (syscall) or the interrupt gate cleared IF. The boot task must
         * get its timer/network interrupts back or net_poll()/hlt stalls. */
        interrupts_enable();
    }
    next->state = TASK_RUNNING;
    g_current = next;
}

void task_yield(void)
{
    Task *cur = g_current;
    Task *next;
    if (cur == NULL) return;
    next = pick_next();
    if (next == NULL || next == cur) return;
    if (cur->state == TASK_RUNNING) cur->state = TASK_READY;
    switch_to(next);
    task_switch(&cur->saved_rsp, next->saved_rsp);
    /* Resumed: the scheduler that picked us marked us TASK_RUNNING. */
    cur->state = TASK_RUNNING;
}

/* Block the current task until an event happens. The scheduler runs other ready
 * tasks; task_exit_code()/task_wake_pipe() mark us READY again. */
void task_block(int kind, int arg)
{
    Task *cur = g_current;
    Task *next;
    if (cur == NULL) return;
    cur->state = TASK_BLOCKED;
    cur->wait_kind = kind;
    cur->wait_arg = arg;
    next = pick_next();
    if (next == NULL) {
        cur->state = TASK_RUNNING;
        cur->wait_kind = WAIT_NONE;
        return;
    }
    switch_to(next);
    task_switch(&cur->saved_rsp, next->saved_rsp);
    cur->state = TASK_RUNNING;
    cur->wait_kind = WAIT_NONE;
    cur->wait_arg = 0;
}

/* Wake every task blocked on this pipe in the given direction. */
void task_wake_futex(int slot)
{
    int i;
    for (i = 0; i < MAX_TASKS; i++) {
        Task *t = &g_tasks[i];
        if (t->state == TASK_BLOCKED && t->wait_kind == WAIT_FUTEX &&
            t->wait_arg == slot) {
            t->wait_kind = WAIT_NONE;
            t->state = TASK_READY;
        }
    }
}

void task_wake_pipe(int pipe_id, int kind)
{
    int i;
    for (i = 0; i < MAX_TASKS; i++) {
        Task *t = &g_tasks[i];
        if (t->state == TASK_BLOCKED && t->wait_kind == kind &&
            t->wait_arg == pipe_id) {
            t->wait_kind = WAIT_NONE;
            t->state = TASK_READY;
        }
    }
}

void task_exit_code(int code)
{
    Task *self = g_current;
    Task *next;
    Task *parent;
    if (self == NULL) {
        for (;;) __asm__ volatile("hlt");
    }
    self->exit_code = code;
    self->state = TASK_ZOMBIE;
    self->wait_kind = WAIT_NONE;
    parent = task_get(self->ppid);
    if (parent != NULL && parent->state == TASK_BLOCKED &&
        parent->wait_kind == WAIT_CHILD &&
        (parent->wait_arg == -1 || parent->wait_arg == self->pid)) {
        parent->wait_kind = WAIT_NONE;
        parent->state = TASK_READY;
    }
    /* v0.5: a parent with a SIGCHLD handler must see the child's exit. The
     * default SIGCHLD disposition is "ignore", so a parent that never installed
     * a handler simply has the bit dropped at its next syscall return. */
    if (parent != NULL) signal_notify_child_exit(parent, self->pid);
    next = pick_next();
    if (next == NULL) {
        kprintf("[sched] pid %d exited (%d); no runnable task, halting\n",
                self->pid, code);
        for (;;) __asm__ volatile("hlt");
    }
    switch_to(next);
    task_switch(&self->saved_rsp, next->saved_rsp);
    for (;;) __asm__ volatile("hlt");
}

void task_reap(Task *t)
{
    int i;
    if (t == NULL) return;
    if (t->cr3 != 0) {
        for (i = 0; i < t->nframes && i < 16; i++) {
            if (t->frames[i] != 0) paging_free_2m(t->frames[i]);
        }
        t->nframes = 0;
        paging_space_destroy(t->cr3);
        t->cr3 = 0;
    }
    t->state = TASK_FREE;
    t->is_user = 0;
}

void task_exit(void)
{
    Task *self = g_current;
    Task *next;
    if (self == NULL) {
        for (;;) __asm__ volatile("hlt");
    }
    self->state = TASK_FREE;
    self->wait_kind = WAIT_NONE;
    next = pick_next();
    if (next == NULL) {
        kprintf("[sched] no runnable task left; halting\n");
        for (;;) __asm__ volatile("hlt");
    }
    next->state = TASK_RUNNING;
    g_current = next;
    task_switch(&self->saved_rsp, next->saved_rsp);
    for (;;) __asm__ volatile("hlt");
}

int task_count(void)
{
    int i, n = 0;
    for (i = 0; i < MAX_TASKS; i++) {
        if (g_tasks[i].state != TASK_FREE) n++;
    }
    return n;
}

/* Find a zombie child of `ppid` (target -1 = any). Used by wait4. */
Task *task_child_zombie(int ppid, int target)
{
    int i;
    for (i = 0; i < MAX_TASKS; i++) {
        Task *t = &g_tasks[i];
        if (t->state != TASK_ZOMBIE || t->ppid != ppid) continue;
        if (target != -1 && t->pid != target) continue;
        return t;
    }
    return NULL;
}

/* Does `ppid` still have a live (non-zombie) child matching target? */
int task_child_exists(int ppid, int target)
{
    int i;
    for (i = 0; i < MAX_TASKS; i++) {
        Task *t = &g_tasks[i];
        if (t->state == TASK_FREE || t->ppid != ppid) continue;
        if (target != -1 && t->pid != target) continue;
        return 1;
    }
    return 0;
}
Task *task_get(int pid)
{
    int i;
    for (i = 0; i < MAX_TASKS; i++) {
        if (g_tasks[i].state != TASK_FREE && g_tasks[i].pid == pid) return &g_tasks[i];
    }
    return NULL;
}

/* Direct slot access for callers that must walk every live task (kill(-1)). */
Task *task_at(int idx)
{
    if (idx < 0 || idx >= MAX_TASKS) return NULL;
    if (g_tasks[idx].state == TASK_FREE) return NULL;
    return &g_tasks[idx];
}

Task *task_find_by_name(const char *name)
{
    int i;
    for (i = 0; i < MAX_TASKS; i++) {
        if (g_tasks[i].state != TASK_FREE && strcmp(g_tasks[i].name, name) == 0)
            return &g_tasks[i];
    }
    return NULL;
}

void task_dump(void)
{

    static const char *names[] = { "free", "ready", "running", "blocked", "zombie" };
    int i;
    kprintf("[sched] %-4s %-10s %-8s %s\n", "pid", "name", "state", "cr3");
    for (i = 0; i < MAX_TASKS; i++) {
        Task *t = &g_tasks[i];
        if (t->state == TASK_FREE) continue;
        kprintf("[sched] %-4d %-10s %-8s %x%s\n", t->pid, t->name,
                names[(int)t->state], (unsigned)t->cr3,
                t == g_current ? "  <- current" : "");
    }
}

/* ------------------------------------------------------------------------- */
/* Boot-time self test: two kernel tasks interleave 3 steps each, then the    */
/* boot task must get control back with both finished.                       */
/* ------------------------------------------------------------------------- */
static volatile int g_demo_done;
static volatile int g_demo_a;
static volatile int g_demo_b;

static void demo_task(void *arg)
{
    const char *nm = (const char *)arg;
    int i, steps = 0;
    for (i = 0; i < 3; i++) {
        kprintf("[sched] %s step %d (pid %d)\n", nm, i,
                g_current ? g_current->pid : -1);
        steps++;
        task_yield();
    }
    if (nm[0] == 'A') g_demo_a = steps; else g_demo_b = steps;
    g_demo_done = g_demo_done + 1;
}

int task_selftest(void)
{
    Task *a, *b;
    int guard = 0;
    int ok;
    g_demo_done = 0;
    g_demo_a = 0;
    g_demo_b = 0;
    a = task_create("demo-a", demo_task, (void *)"A");
    b = task_create("demo-b", demo_task, (void *)"B");
    if (a == NULL || b == NULL) {
        kprintf("[sched] selftest FAIL: cannot create tasks\n");
        return -1;
    }
    while (g_demo_done < 2 && guard < 400) {
        task_yield();
        guard++;
    }
    ok = (g_demo_done == 2 && g_demo_a == 3 && g_demo_b == 3);
    kprintf("[sched] selftest %s: done=%d A=%d B=%d yields=%d\n",
            ok ? "PASS" : "FAIL", (int)g_demo_done, (int)g_demo_a,
            (int)g_demo_b, guard);
    return ok ? 0 : -1;
}
