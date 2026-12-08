/* os/user/socktest.c -- AF_UNIX socketpair round trip (v0.6 socket slice).
 *
 * Freestanding static x86-64 Linux ELF (same contract as capp.c): no libc,
 * raw syscalls.  Creates a socketpair, sends "ping" on one endpoint, receives
 * it on the other and prints "sockpair-ok".
 */
#include "mini_libc.h"

static inline long sc4(long n, long a, long b, long c, long d)
{
    register long r10 __asm__("r10") = d;
    long r;
    __asm__ volatile ("syscall"
                      : "=a" (r)
                      : "a" (n), "D" (a), "S" (b), "d" (c), "r" (r10)
                      : "rcx", "r11", "memory");
    return r;
}

static inline long sc6(long n, long a, long b, long c, long d, long e, long f)
{
    register long r10 __asm__("r10") = d;
    register long r8 __asm__("r8") = e;
    register long r9 __asm__("r9") = f;
    long r;
    __asm__ volatile ("syscall"
                      : "=a" (r)
                      : "a" (n), "D" (a), "S" (b), "d" (c),
                        "r" (r10), "r" (r8), "r" (r9)
                      : "rcx", "r11", "memory");
    return r;
}

#define SYS_SENDTO     44
#define SYS_RECVFROM   45
#define SYS_SOCKETPAIR 53

static const char ok_msg[] = "sockpair-ok\n";
static const char done_msg[] = "socktest done\n";
static const char fail_msg[] = "sockpair-fail\n";

int _start(void)
{
    int sv[2];
    char msg[4];
    char buf[8];
    long n;

    msg[0] = 'p'; msg[1] = 'i'; msg[2] = 'n'; msg[3] = 'g';
    if (sc4(SYS_SOCKETPAIR, 1, 1, 0, (long)sv) != 0) {
        sys_write(1, fail_msg, sizeof(fail_msg) - 1);
        sys_exit(1);
    }
    if (sc6(SYS_SENDTO, sv[0], (long)msg, 4, 0, 0, 0) != 4) {
        sys_write(1, fail_msg, sizeof(fail_msg) - 1);
        sys_exit(2);
    }
    n = sc6(SYS_RECVFROM, sv[1], (long)buf, 4, 0, 0, 0);
    if (n != 4 || buf[0] != 'p' || buf[1] != 'i' || buf[2] != 'n' ||
        buf[3] != 'g') {
        sys_write(1, fail_msg, sizeof(fail_msg) - 1);
        sys_exit(3);
    }
    sys_write(1, ok_msg, sizeof(ok_msg) - 1);
    sys_write(1, done_msg, sizeof(done_msg) - 1);
    sys_exit(0);
}
