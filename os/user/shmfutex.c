/* os/user/shmfutex.c -- MAP_SHARED frame + futex across fork.
 *
 * mmap(MAP_SHARED|MAP_ANONYMOUS) one 2 MiB frame, fork, child blocks in
 * FUTEX_WAIT on a word inside the shared frame; the parent writes the word and
 * calls FUTEX_WAKE. Works only if both processes map the same physical frame.
 */
#include "mini_libc.h"

static inline long sc3(long n, long a, long b, long c)
{
    long r;
    __asm__ volatile ("syscall"
                      : "=a" (r)
                      : "a" (n), "D" (a), "S" (b), "d" (c)
                      : "rcx", "r11", "memory");
    return r;
}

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

#define SYS_MMAP   9
#define SYS_FORK   57
#define SYS_WAIT4  61
#define SYS_FUTEX  202
#define FUTEX_WAIT 0
#define FUTEX_WAKE 1

static const char ok_msg[] = "shm-futex-ok\n";
static const char fail_msg[] = "shm-futex-fail\n";

static volatile unsigned int *g_word;

__attribute__((noinline)) static void child_loop(void)
{
    volatile unsigned int *word = g_word;
    int i;
    for (i = 0; i < 2000; i++) {
        long r = sc6(SYS_FUTEX, (long)word, FUTEX_WAIT, 0, 0, 0, 0);
        if (*word != 0) break;
        if (r == -11 && *word != 0) break;
        (void)sc3(24, 0, 0, 0);
    }
    if (*word != 0) {
        sys_write(1, ok_msg, sizeof(ok_msg) - 1);
        sys_exit(0);
    }
    sys_write(1, fail_msg, sizeof(fail_msg) - 1);
    sys_exit(2);
}

int _start(void)
{
    long base;
    volatile unsigned int *word;
    int pid, i;

    base = sc6(SYS_MMAP, 0, 0x200000, 3, 0x21, (long)-1, 0);
    if (base < 0) {
        sys_write(1, fail_msg, sizeof(fail_msg) - 1);
        sys_exit(1);
    }
    word = (volatile unsigned int *)base;
    g_word = word;
    *word = 0;

    pid = (int)sc3(SYS_FORK, 0, 0, 0);
    if (pid == 0) {
        (void)i;
        child_loop();
    }
    *word = 1;
    (void)sc6(SYS_FUTEX, (long)word, FUTEX_WAKE, 1, 0, 0, 0);
    (void)sc4(SYS_WAIT4, pid, 0, 0, 0);
    sys_exit(0);
}
