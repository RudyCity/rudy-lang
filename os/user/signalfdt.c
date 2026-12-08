/* os/user/signalfdt.c -- block SIGUSR1, queue it, read it via signalfd. */
#include "mini_libc.h"

static inline long sc3(long n, long a, long b, long c)
{
    long r;
    __asm__ volatile ("syscall" : "=a" (r)
                      : "a" (n), "D" (a), "S" (b), "d" (c)
                      : "rcx", "r11", "memory");
    return r;
}

static inline long sc4(long n, long a, long b, long c, long d)
{
    register long r10 __asm__("r10") = d;
    long r;
    __asm__ volatile ("syscall" : "=a" (r)
                      : "a" (n), "D" (a), "S" (b), "d" (c), "r" (r10)
                      : "rcx", "r11", "memory");
    return r;
}

struct pollfd { int fd; short events; short revents; };

int _start(void)
{
    __asm__ volatile ("andq $-16, %%rsp\n\tsubq $8, %%rsp" ::: "memory");
    unsigned long mask = 1UL << (10 - 1);     /* SIGUSR1 */
    unsigned long pend = 0;
    int fd, pid;
    struct pollfd pf;
    const char ok[] = "signalfd-ok\n";
    const char bad[] = "signalfd-fail\n";

    pid = (int)sc3(39, 0, 0, 0);               /* getpid */
    fd = (int)sc4(282, (long)-1, (long)&mask, 8, 0);   /* signalfd(-1,&mask,8,0) */
    if (fd < 0 || pid <= 0) { sys_write(1, bad, sizeof(bad) - 1); sys_exit(1); }
    if (sc4(14, 0, (long)&mask, 0, 8) != 0) {  /* rt_sigprocmask(BLOCK,&mask,0,8) */
        sys_write(1, bad, sizeof(bad) - 1); sys_exit(2);
    }
    if (sc3(62, pid, 10, 0) != 0) {            /* kill(self, SIGUSR1) */
        sys_write(1, bad, sizeof(bad) - 1); sys_exit(3);
    }
    pf.fd = fd; pf.events = 1; pf.revents = 0;
    if (sc3(7, (long)&pf, 1, 0) != 1 || !(pf.revents & 1)) {
        sys_write(1, bad, sizeof(bad) - 1); sys_exit(4);
    }
    if (sc3(0, fd, (long)&pend, 8) != 8 || !(pend & mask)) {
        sys_write(1, bad, sizeof(bad) - 1); sys_exit(5);
    }
    sys_write(1, ok, sizeof(ok) - 1);
    sys_exit(0);
}
