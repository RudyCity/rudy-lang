/* RudyOS v0.5 signal layer: POSIX signal state and ring-3 delivery.
 *
 * The ABI is the Linux x86-64 one that musl (and glibc) expect:
 *   - kernel struct sigaction is 32 bytes: {handler, flags, restorer, mask}
 *     with SA_RESTORER mandatory for a real handler (the kernel must jump back
 *     through the restorer the C library installed, not a synthesized stub);
 *   - rt_sigframe = {pretcode, ucontext, siginfo}, the ucontext's sigcontext
 *     carrying every general register, RSP, RIP and RFLAGS;
 *   - rt_sigreturn reads that frame back and restores the interrupted context.
 *
 * Delivery happens once per syscall return (signal_deliver_pending), so a
 * handler runs on the user stack of the interrupted context exactly as it does
 * on Linux. Pending-but-blocked signals stay queued until rt_sigprocmask
 * unblocks them.
 */
#ifndef SIGNAL_H
#define SIGNAL_H

#include "rudyos.h"

#define RUDY_NSIG        65          /* signal numbers 1..64 */

/* sigaction sa_flags bits we understand. */
#define SA_RESTORER_F    0x04000000u
#define SA_SIGINFO_F     0x00000004u
#define SA_NODEFER_F     0x40000000u
#define SA_RESETHAND_F   0x80000000u

/* Kernel sigaction ABI layout: {handler, flags, restorer, mask}. */
typedef struct {
    u64 handler;        /* 0 = SIG_DFL, 1 = SIG_IGN, else user address */
    u32 flags;
    u32 reserved;
    u64 restorer;
} SigAction;

typedef struct {
    SigAction act[RUDY_NSIG];
    u64 pending;        /* bits sig-1 for signals 1..64 */
    u64 blocked;
} SigState;

struct Task;

/* Queue a signal on a task; wakes it if it is blocked so it can return to user
 * mode and take the handler (Linux would also interrupt the syscall with
 * EINTR; v0.5 M1 only guarantees delivery on the next syscall return). */
int  signal_send(struct Task *t, int sig);

/* SIGCHLD bookkeeping: called by task_exit_code() for the parent. */
void signal_notify_child_exit(struct Task *parent, int child_pid);

/* Deliver at most one pending unblocked signal by rewriting the return frame.
 * Called at the end of syscall_dispatch() for a user task. */
void signal_deliver_pending(Regs *r);

/* Syscall implementations (numbers 13/14/15/62/131/234). */
u64 sys_rt_sigaction(u64 sig, u64 act_u, u64 oldact_u, u64 setsize);
u64 sys_rt_sigprocmask(u64 how, u64 set_u, u64 oldset_u, u64 setsize);
u64 sys_rt_sigreturn(Regs *r);
u64 sys_sigaltstack(u64 ss_u, u64 old_ss_u);
u64 sys_kill(u64 pid, u64 sig);
u64 sys_tgkill(u64 tgid, u64 tid, u64 sig);

#endif
