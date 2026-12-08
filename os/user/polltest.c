/* os/user/polltest.c -- poll(7) on a pipe. */
#include "mini_libc.h"

static inline long sc3(long n, long a, long b, long c)
{
    long r;
    __asm__ volatile ("syscall" : "=a" (r)
                      : "a" (n), "D" (a), "S" (b), "d" (c)
                      : "rcx", "r11", "memory");
    return r;
}

struct pollfd { int fd; short events; short revents; };

static inline long sc6(long n, long a, long b, long c, long d, long e)
{
    register long r10 __asm__("r10") = d;
    register long r8 __asm__("r8") = e;
    long r;
    __asm__ volatile ("syscall"
                      : "=a" (r)
                      : "a" (n), "D" (a), "S" (b), "d" (c),
                        "r" (r10), "r" (r8)
                      : "rcx", "r11", "memory");
    return r;
}

int _start(void)
{
    int p[2];
    struct pollfd pf;
    long r;
    const char ok[] = "poll-ok\n";
    const char bad[] = "poll-fail\n";

    if (sc3(22, (long)p, 0, 0) != 0) {           /* pipe(2) */
        sys_write(1, bad, sizeof(bad) - 1);
        sys_exit(1);
    }
    if (sc3(1, p[1], (long)"x", 1) != 1) {       /* write */
        sys_write(1, bad, sizeof(bad) - 1);
        sys_exit(2);
    }
    pf.fd = p[0];
    pf.events = 1;                                /* POLLIN */
    pf.revents = 0;
    r = sc3(7, (long)&pf, 1, 0);                  /* poll(..., timeout 0) */
    if (r != 1 || !(pf.revents & 1)) {
        sys_write(1, bad, sizeof(bad) - 1);
        sys_exit(3);
    }
    {
        unsigned long rset = 1UL << p[0];
        long sel = sc6(23, (long)(p[0] + 1), (long)&rset, 0, 0, 0);
        if (sel != 1 || !(rset & (1UL << p[0]))) {
            sys_write(1, bad, sizeof(bad) - 1);
            sys_exit(4);
        }
    }
    sys_write(1, ok, sizeof(ok) - 1);
    sys_exit(0);
}
