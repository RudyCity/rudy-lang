/* os/user/capp.c -- RudyOS userland demo #2 (optional stretch goal).
 *
 * Same contract as hello.S: a real static x86-64 Linux ELF, ET_EXEC @ 0x400000,
 * linked with -nostdlib (no libc, no crt).  Formatted with a manual itoa.
 *
 * Build:
 *   gcc -nostdlib -static -no-pie -fno-stack-protector -O2 \
 *       -Wl,-e,_start -Wl,-T,os/user/user.ld \
 *       -o os/build/capp.elf os/user/capp.c
 */
#include "mini_libc.h"

/* Unsigned decimal conversion; returns number of bytes written to dst. */
static unsigned long utoa(char *dst, unsigned long value)
{
    char tmp[20];
    unsigned long n = 0;
    unsigned long i;

    if (value == 0)
        tmp[n++] = '0';
    while (value != 0) {
        tmp[n++] = (char)('0' + (unsigned char)(value % 10u));
        value /= 10u;
    }
    for (i = 0; i < n; i++)
        dst[i] = tmp[n - 1 - i];
    return n;
}

__attribute__((noreturn)) void _start(void)
{
    static const char line1[] = "C app on RudyOS: static ELF, no libc.\n";
    static const char line2[] = "capp pid: ";
    char buf[48];
    unsigned long len = 0;
    unsigned long i;

    sys_write(1, line1, sizeof(line1) - 1u);

    for (i = 0; i < sizeof(line2) - 1u; i++)
        buf[len++] = line2[i];
    len += utoa(buf + len, (unsigned long)sys_getpid());
    buf[len++] = '\n';
    sys_write(1, buf, len);

    sys_exit(0);
}
