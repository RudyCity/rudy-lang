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

/* NOLOAD arena declared in kernel/linker.ld; zeroed by task_init(). */
static u8 g_stacks[MAX_TASKS][TASK_STACK_SIZE]
    __attribute__((section(".task_stacks"), aligned(16)));

static Task g_tasks[MAX_TASKS];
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
        g_tasks[i].waiting_on = -1;
        g_tasks[i].cr3 = 0;
        for (f = 0; f < 16; f++) g_tasks[i].fd[f] = -1;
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
    t->ppid = g_current ? g_current->pid : 0;
    t->waiting_on = -1;
    t->cr3 = 0;
    for (i = 0; i < 16; i++) t->fd[i] = -1;
    t->fn = fn;
    t->arg = arg;
    strncpy(t->name, name, TASK_NAME_LEN - 1);
    return t;
}

void task_yield(void)
{
    Task *cur = g_current;
    Task *next;
    if (cur == NULL) return;
    next = pick_next();
    if (next == NULL || next == cur) return;
    if (cur->state == TASK_RUNNING) cur->state = TASK_READY;
    next->state = TASK_RUNNING;
    g_current = next;
    task_switch(&cur->saved_rsp, next->saved_rsp);
    /* Resumed: the scheduler that picked us marked us TASK_RUNNING. */
    cur->state = TASK_RUNNING;
}

void task_exit(void)
{
    Task *self = g_current;
    Task *next;
    if (self == NULL) {
        for (;;) __asm__ volatile("hlt");
    }
    self->state = TASK_FREE;
    self->waiting_on = -1;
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

Task *task_get(int pid)
{
    int i;
    for (i = 0; i < MAX_TASKS; i++) {
        if (g_tasks[i].state != TASK_FREE && g_tasks[i].pid == pid) return &g_tasks[i];
    }
    return NULL;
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
