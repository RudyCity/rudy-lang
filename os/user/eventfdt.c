/* os/user/eventfdt.c -- eventfd write/poll/read round trip. */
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

int _start(void)
{
    int fd;
    struct pollfd pf;
    unsigned long v = 1, out = 0;
    const char ok[] = "eventfd-ok\n";
    const char bad[] = "eventfd-fail\n";

    fd = (int)sc3(284, 0, 0, 0);              /* eventfd(0, 0) */
    if (fd < 0) { sys_write(1, bad, sizeof(bad) - 1); sys_exit(1); }
    if (sc3(1, fd, (long)&v, 8) != 8) {       /* write 1 */
        sys_write(1, bad, sizeof(bad) - 1); sys_exit(2);
    }
    pf.fd = fd; pf.events = 1; pf.revents = 0;
    if (sc3(7, (long)&pf, 1, 0) != 1 || !(pf.revents & 1)) {
        sys_write(1, bad, sizeof(bad) - 1); sys_exit(3);
    }
    if (sc3(0, fd, (long)&out, 8) != 8 || out != 1) {
        sys_write(1, bad, sizeof(bad) - 1); sys_exit(4);
    }
    pf.revents = 0;
    if (sc3(7, (long)&pf, 1, 0) != 0) {       /* counter drained: not ready */
        sys_write(1, bad, sizeof(bad) - 1); sys_exit(5);
    }
    sys_write(1, ok, sizeof(ok) - 1);
    sys_exit(0);
}
