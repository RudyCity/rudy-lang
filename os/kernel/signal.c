/* RudyOS v0.5 signal delivery.
 *
 * This is the first real signal implementation for RudyOS: the handlers a musl
 * static binary installs with rt_sigaction() are stored per task, kill()/
 * tgkill() queue a bit, children report SIGCHLD to their parent on exit, and
 * the syscall return path builds a Linux-compatible rt_sigframe on the user
 * stack so the handler runs in ring 3 and rt_sigreturn() restores the
 * interrupted context.
 *
 * Frame layout (x86-64, 440 bytes, as arch/x86/asm/sigframe.h and
 * asm-generic/ucontext.h describe it):
 *
 *   +0    pretcode        -> sa_restorer (musl's __restore_rt)
 *   +8    ucontext.uc_flags
 *   +16   ucontext.uc_link
 *   +24   ucontext.uc_stack (24 bytes: ss_sp, ss_flags, ss_size)
 *   +48   ucontext.uc_mcontext (sigcontext_64, 256 bytes)
 *   +304  ucontext.uc_sigmask (8 bytes)
 *   +312  siginfo (128 bytes)
 *
 * rt_sigreturn() is entered with RSP = frame + 8 (the restorer pops pretcode),
 * so the frame is at RSP - 8.
 */
#include "rudyos.h"
#include "signal.h"
#include "task.h"
#include "proc.h"

#define EFAULT_S 14
#define EINVAL_S 22
#define ESRCH_S  3
#define ENOSYS_S 38

#define ERR_S(e) ((u64)(i64)(-(i64)(e)))

/* Signals whose default disposition is "ignore" vs "stop" (Linux). */
#define SIGKILL_N 9
#define SIGSTOP_N 19
#define SIGCHLD_N 17
#define SIGCONT_N 18
#define SIGURG_N  23
#define SIGWINCH_N 28

/* rt_sigframe offsets. */
#define FR_UC        8
#define FR_CTX       48
#define FR_MASK      304
#define FR_INFO      312
#define FR_SIZE      440
#define FR_REDZONE   128

static u64 sig_bit(int sig) { return 1ULL << (u64)(sig - 1); }

static int sig_valid(int sig) { return sig >= 1 && sig < RUDY_NSIG; }

static int sig_unblockable(int sig) { return sig == SIGKILL_N || sig == SIGSTOP_N; }

static int sig_default_ignored(int sig)
{
    return sig == SIGCHLD_N || sig == SIGCONT_N || sig == SIGURG_N ||
           sig == SIGWINCH_N;
}

static int sig_default_stop(int sig)
{
    return sig == SIGSTOP_N || sig == 20 || sig == 21 || sig == 22;
}

/* The same window syscall.c validates user pointers against. */
static int sig_user_ok(u64 addr, u64 len)
{
    if (addr < USER_BASE) return 0;
    if (addr + len < addr) return 0;
    if (addr + len > 0x40000000ULL) return 0;
    return 1;
}

static u64 load_u64(u64 addr)
{
    return *(const u64 *)(usize)addr;
}

static void store_u64(u64 addr, u64 val)
{
    *(u64 *)(usize)addr = val;
}

/* --------------------------------------------------------------- queueing */

int signal_send(struct Task *t, int sig)
{
    if (t == NULL || t->state == TASK_FREE) return -ESRCH_S;
    if (!sig_valid(sig)) return -EINVAL_S;
    t->sig.pending |= sig_bit(sig);
    if (t->sig.blocked & sig_bit(sig)) return 0;
    /* A blocked task that receives a signal must become runnable again or the
     * delivery would wait for an unrelated event. It resumes inside its
     * syscall, returns to user mode and takes the handler there. */
    if (t->state == TASK_BLOCKED) t->state = TASK_READY;
    return 0;
}

void signal_notify_child_exit(struct Task *parent, int child_pid)
{
    (void)child_pid;
    if (parent == NULL || parent->state == TASK_FREE) return;
    if (!parent->is_user) return;
    parent->sig.pending |= sig_bit(SIGCHLD_N);
}

/* ------------------------------------------------------------ frame build */

static void frame_build(Regs *r, Task *t, int sig, const SigAction *a)
{
    u64 base = (r->rsp - FR_REDZONE - FR_SIZE) & ~15ULL;
    u8 *f;

    if (!sig_user_ok(base, FR_SIZE)) {
        kprintf("[sig] pid %d: no room for a signal frame, terminating\n", t->pid);
        proc_exit_current(139);         /* 128 + SIGSEGV */
    }
    f = (u8 *)(usize)base;
    memset(f, 0, FR_SIZE);

    store_u64(base + 0, a->restorer);   /* pretcode: musl's __restore_rt */
    /* uc_stack is left zeroed: delivery always uses the interrupted stack. */
    store_u64(base + FR_CTX + 0 * 8, r->r8);
    store_u64(base + FR_CTX + 1 * 8, r->r9);
    store_u64(base + FR_CTX + 2 * 8, r->r10);
    store_u64(base + FR_CTX + 3 * 8, r->r11);
    store_u64(base + FR_CTX + 4 * 8, r->r12);
    store_u64(base + FR_CTX + 5 * 8, r->r13);
    store_u64(base + FR_CTX + 6 * 8, r->r14);
    store_u64(base + FR_CTX + 7 * 8, r->r15);
    store_u64(base + FR_CTX + 8 * 8, r->rdi);
    store_u64(base + FR_CTX + 9 * 8, r->rsi);
    store_u64(base + FR_CTX + 10 * 8, r->rbp);
    store_u64(base + FR_CTX + 11 * 8, r->rbx);
    store_u64(base + FR_CTX + 12 * 8, r->rdx);
    store_u64(base + FR_CTX + 13 * 8, r->rax);
    store_u64(base + FR_CTX + 14 * 8, r->rcx);
    store_u64(base + FR_CTX + 15 * 8, r->rsp);
    store_u64(base + FR_CTX + 16 * 8, r->rip);
    store_u64(base + FR_CTX + 17 * 8, r->rflags);
    store_u64(base + FR_CTX + 18 * 8, r->cs & 0xFFFFULL);   /* cs|gs|fs|pad */
    store_u64(base + FR_MASK, t->sig.blocked);

    /* siginfo: SI_USER (0) so the handler sees who sent it. */
    store_u64(base + FR_INFO + 0, ((u64)(u32)sig) | ((u64)0 << 32)); /* signo|errno */
    store_u64(base + FR_INFO + 8, ((u64)0 << 32) | 0);              /* code|pad */
    store_u64(base + FR_INFO + 16,
              ((u64)(u32)(t->pid) << 32) | 0);                      /* pid|uid */

    if (!(a->flags & SA_NODEFER_F)) t->sig.blocked |= sig_bit(sig);

    /* Enter the handler: rdi = signal, rsi = &siginfo, rdx = &ucontext. */
    r->rip = a->handler;
    r->rsp = base;
    r->rdi = (u64)sig;
    r->rsi = base + FR_INFO;
    r->rdx = base + FR_UC;
    r->rax = 0;
    r->cs = 0x1B;
    r->ss = 0x23;
}

/* ------------------------------------------------------------- delivery */

void signal_deliver_pending(Regs *r)
{
    Task *t = task_current();
    int sig;

    if (t == NULL || !t->is_user || r == NULL) return;
    if (r->cs != 0x1B) return;          /* only when returning to ring 3 */

    for (sig = 1; sig < RUDY_NSIG; sig++) {
        u64 bit = sig_bit(sig);
        SigAction *a;

        if (!(t->sig.pending & bit)) continue;
        if ((t->sig.blocked & bit) && !sig_unblockable(sig)) continue;

        t->sig.pending &= ~bit;
        a = &t->sig.act[sig];

        if (a->handler == 1ULL) continue;               /* SIG_IGN */
        if (a->handler == 0ULL) {                       /* SIG_DFL */
            if (sig_default_ignored(sig)) continue;
            if (sig_default_stop(sig)) {
                /* Stop/continue are not implemented in v0.5 M1; drop the
                 * signal rather than wedging the scheduler. */
                kprintf("[sig] pid %d: signal %d (stop) not implemented\n",
                        t->pid, sig);
                continue;
            }
            kprintf("[sig] pid %d terminated by signal %d\n", t->pid, sig);
            proc_exit_current(128 + sig);
            return;                                     /* not reached */
        }
        /* A real handler needs the C library's restorer; without it there is
         * no way back from the handler (Linux rejects this on x86-64 too). */
        if (!(a->flags & SA_RESTORER_F) || a->restorer == 0) {
            kprintf("[sig] pid %d: signal %d handler has no restorer\n",
                    t->pid, sig);
            proc_exit_current(128 + sig);
            return;
        }
        if (a->flags & SA_RESETHAND_F) a->handler = 0;
        frame_build(r, t, sig, a);
        return;                          /* one signal per syscall return */
    }
}

/* ------------------------------------------------------- syscall handlers */

u64 sys_rt_sigaction(u64 sig, u64 act_u, u64 oldact_u, u64 setsize)
{
    Task *t = task_current();
    u64 abi[4];

    if (t == NULL || !t->is_user) return ERR_S(EINVAL_S);
    if (!sig_valid((int)sig)) return ERR_S(EINVAL_S);
    if (setsize != 8) return ERR_S(EINVAL_S);

    if (oldact_u != 0) {
        SigAction *o = &t->sig.act[sig];
        abi[0] = o->handler;
        abi[1] = (u64)o->flags;
        abi[2] = o->restorer;
        abi[3] = 0;                     /* sa_mask is not tracked per handler */
        if (!sig_user_ok(oldact_u, 32)) return ERR_S(EFAULT_S);
        memcpy((void *)(usize)oldact_u, abi, 32);
    }
    if (act_u != 0) {
        if (!sig_user_ok(act_u, 32)) return ERR_S(EFAULT_S);
        if (sig_unblockable((int)sig)) return ERR_S(EINVAL_S);
        memcpy(abi, (const void *)(usize)act_u, 32);
        t->sig.act[sig].handler  = abi[0];
        t->sig.act[sig].flags    = (u32)abi[1];
        t->sig.act[sig].restorer = abi[2];
    }
    return 0;
}

u64 sys_rt_sigprocmask(u64 how, u64 set_u, u64 oldset_u, u64 setsize)
{
    Task *t = task_current();
    u64 set = 0, cur, next;

    if (t == NULL || !t->is_user) return ERR_S(EINVAL_S);
    if (setsize != 8) return ERR_S(EINVAL_S);
    cur = t->sig.blocked;

    if (oldset_u != 0) {
        if (!sig_user_ok(oldset_u, 8)) return ERR_S(EFAULT_S);
        store_u64(oldset_u, cur);
    }
    if (set_u == 0) return 0;
    if (!sig_user_ok(set_u, 8)) return ERR_S(EFAULT_S);
    set = load_u64(set_u);

    switch (how) {
    case 0: next = cur | set; break;            /* SIG_BLOCK */
    case 1: next = cur & ~set; break;           /* SIG_UNBLOCK */
    case 2: next = set; break;                  /* SIG_SETMASK */
    default: return ERR_S(EINVAL_S);
    }
    /* SIGKILL/SIGSTOP can never be blocked; Linux silently clears the bits. */
    next &= ~(sig_bit(SIGKILL_N) | sig_bit(SIGSTOP_N));
    t->sig.blocked = next;
    return 0;
}

u64 sys_rt_sigreturn(Regs *r)
{
    Task *t = task_current();
    u64 base, saved_rax;

    if (t == NULL || !t->is_user || r == NULL) return ERR_S(EINVAL_S);
    base = r->rsp - 8;                  /* restorer popped pretcode */
    if (!sig_user_ok(base, FR_SIZE)) return ERR_S(EFAULT_S);

    saved_rax = load_u64(base + FR_CTX + 13 * 8);
    r->r8  = load_u64(base + FR_CTX + 0 * 8);
    r->r9  = load_u64(base + FR_CTX + 1 * 8);
    r->r10 = load_u64(base + FR_CTX + 2 * 8);
    r->r11 = load_u64(base + FR_CTX + 3 * 8);
    r->r12 = load_u64(base + FR_CTX + 4 * 8);
    r->r13 = load_u64(base + FR_CTX + 5 * 8);
    r->r14 = load_u64(base + FR_CTX + 6 * 8);
    r->r15 = load_u64(base + FR_CTX + 7 * 8);
    r->rdi = load_u64(base + FR_CTX + 8 * 8);
    r->rsi = load_u64(base + FR_CTX + 9 * 8);
    r->rbp = load_u64(base + FR_CTX + 10 * 8);
    r->rbx = load_u64(base + FR_CTX + 11 * 8);
    r->rdx = load_u64(base + FR_CTX + 12 * 8);
    r->rcx = load_u64(base + FR_CTX + 14 * 8);
    r->rsp = load_u64(base + FR_CTX + 15 * 8);
    r->rip = load_u64(base + FR_CTX + 16 * 8);
    r->rflags = load_u64(base + FR_CTX + 17 * 8);
    {
        u64 cs = load_u64(base + FR_CTX + 18 * 8) & 0xFFFFULL;
        r->cs = (cs != 0) ? cs : 0x1B;
    }
    r->ss = 0x23;
    t->sig.blocked = load_u64(base + FR_MASK) &
                     ~(sig_bit(SIGKILL_N) | sig_bit(SIGSTOP_N));
    return saved_rax;
}

u64 sys_sigaltstack(u64 ss_u, u64 old_ss_u)
{
    Task *t = task_current();

    if (t == NULL || !t->is_user) return ERR_S(EINVAL_S);
    if (old_ss_u != 0) {
        u64 z[3] = { 0, 0, 0 };
        if (!sig_user_ok(old_ss_u, 24)) return ERR_S(EFAULT_S);
        memcpy((void *)(usize)old_ss_u, z, 24);
    }
    (void)ss_u;             /* alternate signal stacks are not delivered to yet */
    return 0;
}

u64 sys_kill(u64 pid, u64 sig)
{
    Task *me = task_current();
    int i;

    if (!sig_valid((int)sig) && sig != 0) return ERR_S(EINVAL_S);
    if (pid == 0) pid = (u64)(me ? me->pid : 1);

    if (pid == (u64)-1) {                       /* every user process */
        for (i = 0; i < MAX_TASKS; i++) {
            Task *t = task_at(i);
            if (t == NULL || !t->is_user || t == me) continue;
            if (sig != 0) signal_send(t, (int)sig);
        }
        return 0;
    }
    {
        Task *t = task_get((int)pid);
        if (t == NULL) return ERR_S(ESRCH_S);
        if (sig == 0) return 0;                 /* existence probe */
        if (signal_send(t, (int)sig) != 0) return ERR_S(ESRCH_S);
    }
    return 0;
}

u64 sys_tgkill(u64 tgid, u64 tid, u64 sig)
{
    (void)tgid;                 /* no thread groups yet: tid == task pid */
    return sys_kill(tid, sig);
}
