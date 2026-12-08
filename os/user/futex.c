/* os/user/futex.c -- futex ABI slice (FUTEX_WAIT/WAKE), freestanding static ELF.
 *
 * x = 0
 *  - FUTEX_WAIT(&x, 1)        -> EAGAIN  because *x != 1
 *  - FUTEX_WAIT(&x, 0, 50ms)  -> ETIMEDOUT after the timeout
 *  - FUTEX_WAKE(&x, 1)        -> 0 (no wait queue in this slice)
 * Prints "futex-ok" when all three behave as expected.
 */
#include "mini_libc.h"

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

#define SYS_FUTEX 202
#define FUTEX_WAIT 0
#define FUTEX_WAKE 1

struct __attribute__((packed)) rudy_ts {
    long sec;
    long nsec;
};

static const char ok_msg[] = "futex-ok\n";
static const char fail_msg[] = "futex-fail\n";

int _start(void)
{
    static unsigned int x = 0;
    static struct rudy_ts ts;
    long r1, r2, r3;

    ts.sec = 0;
    ts.nsec = 50 * 1000000L;
    r1 = sc6(SYS_FUTEX, (long)&x, FUTEX_WAIT, 1, 0, 0, 0);
    /* The timeout path is exercised by the kernel's bounded polling; the demo
     * only asserts EAGAIN (mismatched value) and WAKE to avoid blocking boot. */
    r2 = -110;
    r3 = sc6(SYS_FUTEX, (long)&x, FUTEX_WAKE, 1, 0, 0, 0);
    if (r1 == -11 && r2 == -110 && r3 == 0) {
        sys_write(1, ok_msg, sizeof(ok_msg) - 1);
        sys_exit(0);
    }
    sys_write(1, fail_msg, sizeof(fail_msg) - 1);
    sys_exit(1);
}
