/* os/user/sysinfot.c -- sysinfo(99) sanity check. */
#include "mini_libc.h"

static inline long sc2(long n, long a, long b)
{
    long r;
    __asm__ volatile ("syscall" : "=a" (r)
                      : "a" (n), "D" (a), "S" (b)
                      : "rcx", "r11", "memory");
    return r;
}

struct sysinfo {
    long uptime;
    unsigned long loads[3];
    unsigned long totalram, freeram, sharedram, bufferram;
    unsigned long totalswap, freeswap;
    unsigned short procs, pad;
    unsigned long totalhigh, freehigh;
    unsigned int mem_unit;
    char _f[20 - 2 * sizeof(unsigned long) - sizeof(unsigned int)];
};

int _start(void)
{
    struct sysinfo si;
    const char ok[] = "sysinfo-ok\n";
    const char bad[] = "sysinfo-fail\n";

    if (sc2(99, (long)&si, 0) != 0 || si.totalram == 0 || si.procs == 0) {
        sys_write(1, bad, sizeof(bad) - 1);
        sys_exit(1);
    }
    sys_write(1, ok, sizeof(ok) - 1);
    sys_exit(0);
}
