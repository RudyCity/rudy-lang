/* os/user/timerfdt.c -- timerfd one-shot + poll + read. */
#include "mini_libc.h"

static inline long sc2(long n, long a, long b)
{
    long r;
    __asm__ volatile ("syscall" : "=a" (r)
                      : "a" (n), "D" (a), "S" (b)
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
struct itimerspec { unsigned long sec, nsec, isec, insec; };

int _start(void)
{
    __asm__ volatile ("andq $-16, %%rsp\n\tsubq $8, %%rsp" ::: "memory");
    int fd;
    struct pollfd pf;
    struct itimerspec its = {0, 0, 0, 0};
    unsigned long n = 0;
    const char ok[] = "timerfd-ok\n";
    const char bad[] = "timerfd-fail\n";

    its.sec = 0;
    its.nsec = 50 * 1000 * 1000;          /* 50 ms */
    fd = (int)sc2(283, 1, 0);             /* timerfd_create(MONOTONIC, 0) */
    if (fd < 0) { sys_write(1, bad, sizeof(bad) - 1); sys_exit(1); }
    if (sc4(286, fd, 0, (long)&its, 0) != 0) {
        sys_write(1, bad, sizeof(bad) - 1); sys_exit(2);
    }
    {
        unsigned long ts[2];
        ts[0] = 0;
        ts[1] = 120 * 1000 * 1000;        /* sleep 120 ms */
        (void)sc2(35, (long)ts, 0);        /* nanosleep */
    }
    pf.fd = fd; pf.events = 1; pf.revents = 0;
    {
        int i, ready = 0;
        for (i = 0; i < 4000; i++) {
            pf.revents = 0;
            if (sc4(7, (long)&pf, 1, 0, 0) == 1 && (pf.revents & 1)) {
                ready = 1;
                break;
            }
            (void)sc2(24, 0, 0);          /* sched_yield */
        }
        if (!ready) {
            sys_write(1, bad, sizeof(bad) - 1); sys_exit(3);
        }
    }
    if (sc4(0, fd, (long)&n, 8, 0) != 8 || n < 1) {
        sys_write(1, bad, sizeof(bad) - 1); sys_exit(4);
    }
    sys_write(1, ok, sizeof(ok) - 1);
    sys_exit(0);
}
