/* os/user/unixsock.c -- AF_UNIX bind/listen/accept/connect demo (freestanding).
 *
 * Single-process round trip: bind+listen a path, connect a client socket to it,
 * accept() the queued connection, send "hello" from the client and receive it
 * on the accepted server socket. This exercises the path registry, the accept
 * queue and send/recv without relying on scheduler interleaving.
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

#define SYS_SOCKET    41
#define SYS_CONNECT   42
#define SYS_ACCEPT    43
#define SYS_BIND      49
#define SYS_LISTEN    50
#define SYS_GETSOCKNAME 51
#define SYS_GETPEERNAME 52
#define SYS_SHUTDOWN  48
#define SYS_SENDTO    44
#define SYS_RECVFROM  45

static const char ok_msg[] = "unix-ok\n";
static const char fail_msg[] = "unix-fail\n";

struct sockaddr_un_local {
    unsigned short fam;
    char path[15];
};

int _start(void)
{
    static struct sockaddr_un_local sa;
    static char tx[5];
    static char rx[8];
    int lfd, cfd, sfd;
    long r;
    int i;

    sa.fam = 1;
    tx[0] = 'h'; tx[1] = 'e'; tx[2] = 'l'; tx[3] = 'l'; tx[4] = 'o';
    {
        const char *p = "/tmp/rudy.sock";
        for (i = 0; i < 14; i++) sa.path[i] = p[i];
        sa.path[14] = 0;
    }
    lfd = (int)sc3(SYS_SOCKET, 1, 1, 0);
    if (lfd < 0) { sys_write(1, fail_msg, sizeof(fail_msg) - 1); sys_exit(1); }
    if (sc3(SYS_BIND, lfd, (long)&sa, 17) != 0) {
        sys_write(1, fail_msg, sizeof(fail_msg) - 1); sys_exit(2);
    }
    if (sc3(SYS_LISTEN, lfd, 4, 0) != 0) {
        sys_write(1, fail_msg, sizeof(fail_msg) - 1); sys_exit(3);
    }
    {
        static char name[64];
        static unsigned int nlen;
        int i, ok = 0;
        if (sc3(SYS_GETSOCKNAME, lfd, (long)name, (long)&nlen) == 0) {
            const char *want = "/tmp/rudy.sock";
            ok = 1;
            for (i = 0; i < 14; i++) if (name[2 + i] != want[i]) ok = 0;
            if (name[16] != 0) ok = 0;
        }
        sys_write(1, ok ? "unix-name-ok\n" : "unix-name-fail\n",
                  ok ? 13 : 15);
    }
    cfd = (int)sc3(SYS_SOCKET, 1, 1, 0);
    if (cfd < 0) { sys_write(1, fail_msg, sizeof(fail_msg) - 1); sys_exit(4); }
    if (sc3(SYS_CONNECT, cfd, (long)&sa, 17) != 0) {
        sys_write(1, fail_msg, sizeof(fail_msg) - 1); sys_exit(5);
    }
    sfd = (int)sc3(SYS_ACCEPT, lfd, 0, 0);
    if (sfd < 0) { sys_write(1, fail_msg, sizeof(fail_msg) - 1); sys_exit(6); }
    {
        static char peer[8];
        static unsigned int plen;
        int ok = (sc3(SYS_GETPEERNAME, sfd, (long)peer, (long)&plen) == 0 &&
                  peer[0] == 1 && plen >= 2);
        sys_write(1, ok ? "unix-peer-ok\n" : "unix-peer-fail\n",
                  ok ? 13 : 15);
    }

    r = sc6(SYS_SENDTO, cfd, (long)tx, 5, 0, 0, 0);
    if (r != 5) { sys_write(1, fail_msg, sizeof(fail_msg) - 1); sys_exit(7); }
    if (sc3(SYS_SHUTDOWN, cfd, 1, 0) != 0) {
        sys_write(1, fail_msg, sizeof(fail_msg) - 1); sys_exit(9);
    }
    r = sc6(SYS_RECVFROM, sfd, (long)rx, 5, 0, 0, 0);
    if (r == 5 && rx[0] == 'h' && rx[1] == 'e' && rx[2] == 'l' &&
        rx[3] == 'l' && rx[4] == 'o') {
        sys_write(1, ok_msg, sizeof(ok_msg) - 1);
        sys_exit(0);
    }
    sys_write(1, fail_msg, sizeof(fail_msg) - 1);
    sys_exit(8);
}
