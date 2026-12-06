#!/bin/bash
set -e
OS=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$OS/build/bb/musl" || exit 1
SYS=$OS
LIB=root-musl-dev/usr/lib
INC=root-musl-dev/usr/include
LIBGCC=$(dirname "$(gcc -print-libgcc-file-name)")
OUT=$OS/build

cat > t_printf.c <<'EOF'
#include <stdio.h>
int main(void) { printf("musl static printf works: %d\n", 42); return 0; }
EOF

cat > t_write.c <<'EOF'
#include <unistd.h>
int main(void) { write(1, "musl direct write works\n", 24); return 0; }
EOF

cat > t_ret.c <<'RETEOF'
#include <unistd.h>
#include <sys/uio.h>

static void emit(const char *s, unsigned long n) { write(1, s, n); }

static void hex(unsigned long v) {
    char b[24];
    int i = 24;
    b[--i] = '\n';
    do {
        unsigned d = v & 15u;
        b[--i] = (char)(d < 10 ? '0' + d : 'a' + d - 10);
        v >>= 4;
    } while (v);
    b[--i] = 'x';
    b[--i] = '0';
    b[--i] = '=';
    b[--i] = 'r';
    emit(b + i, (unsigned long)(24 - i));
}

int main(void) {
    static const char a[] = "0123456789abcdefghijklmnopqrstuv";  /* 30 */
    struct iovec v[2];
    v[0].iov_base = (void *)a;
    v[0].iov_len = 20;
    v[1].iov_base = (void *)(a + 20);
    v[1].iov_len = 10;
    long r = writev(1, v, 2);
    emit("writev_ret", 10);
    hex((unsigned long)r);
    return 0;
}
RETEOF

cat > t_unbuf.c <<'EOF'
#include <stdio.h>
int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    printf("musl unbuffered printf works\n");
    return 0;
}
EOF

for name in printf write unbuf ret; do
  gcc -O2 -fno-pie -no-pie -I "$INC" -c t_$name.c -o t_$name.o
  ld -static -nostdlib -e _start -T "$OS/user/app.ld" \
     -o "$OUT/musl_$name.elf" \
     "$LIB/crt1.o" "$LIB/crti.o" t_$name.o "$LIB/libc.a" "$LIB/crtn.o" \
     -L "$LIBGCC" -lgcc
  echo "=== musl_$name.elf"
  readelf -h "$OUT/musl_$name.elf" | egrep 'Type:|Entry point'
  readelf -l "$OUT/musl_$name.elf" | grep LOAD | head -3
  echo "--- native run:"
  "$OUT/musl_$name.elf"; echo "exit=$?"
done

