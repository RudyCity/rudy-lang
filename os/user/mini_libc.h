/* os/user/mini_libc.h -- tiny self-contained Linux syscall wrappers.
 *
 * For freestanding static user programs only: no headers, no libc, no
 * runtime.  The x86-64 Linux syscall ABI is rax = number, rdi/rsi/rdx/r10/
 * r8/r9 = args, result in rax; `syscall` clobbers rcx and r11.
 */
#ifndef RUDYOS_USER_MINI_LIBC_H
#define RUDYOS_USER_MINI_LIBC_H

#define SYS_WRITE  1
#define SYS_GETPID 39
#define SYS_EXIT   60

static inline long sys_write(long fd, const void *buf, unsigned long count)
{
    long ret;
    __asm__ volatile ("syscall"
                      : "=a" (ret)
                      : "a" ((long)SYS_WRITE), "D" (fd), "S" (buf), "d" (count)
                      : "rcx", "r11", "memory");
    return ret;
}

static inline long sys_getpid(void)
{
    long ret;
    __asm__ volatile ("syscall"
                      : "=a" (ret)
                      : "a" ((long)SYS_GETPID)
                      : "rcx", "r11", "memory");
    return ret;
}

static inline __attribute__((noreturn)) void sys_exit(int code)
{
    __asm__ volatile ("syscall"
                      :
                      : "a" ((long)SYS_EXIT), "D" ((long)code)
                      : "rcx", "r11", "memory");
    __builtin_unreachable();
}

#endif /* RUDYOS_USER_MINI_LIBC_H */
