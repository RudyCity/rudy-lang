/* Minimal freestanding string and formatting support. */
#include "rudyos.h"

void *memset(void *dst, int c, usize n)
{
    u8 *d = (u8 *)dst;
    while (n--) *d++ = (u8)c;
    return dst;
}

void *memcpy(void *dst, const void *src, usize n)
{
    u8 *d = (u8 *)dst;
    const u8 *s = (const u8 *)src;
    while (n--) *d++ = *s++;
    return dst;
}

void *memmove(void *dst, const void *src, usize n)
{
    u8 *d = (u8 *)dst;
    const u8 *s = (const u8 *)src;
    if (d < s) {
        while (n--) *d++ = *s++;
    } else {
        d += n;
        s += n;
        while (n--) *--d = *--s;
    }
    return dst;
}

int memcmp(const void *a, const void *b, usize n)
{
    const u8 *x = (const u8 *)a, *y = (const u8 *)b;
    while (n--) {
        if (*x != *y) return (int)*x - (int)*y;
        x++; y++;
    }
    return 0;
}

usize strlen(const char *s)
{
    usize n = 0;
    while (s[n]) n++;
    return n;
}

int strcmp(const char *a, const char *b)
{
    while (*a && *a == *b) { a++; b++; }
    return (int)(u8)*a - (int)(u8)*b;
}

int strncmp(const char *a, const char *b, usize n)
{
    while (n && *a && *a == *b) { a++; b++; n--; }
    if (!n) return 0;
    return (int)(u8)*a - (int)(u8)*b;
}

char *strcpy(char *d, const char *s)
{
    char *r = d;
    while ((*d++ = *s++)) {}
    return r;
}

char *strncpy(char *d, const char *s, usize n)
{
    usize i = 0;
    for (; i < n && s[i]; i++) d[i] = s[i];
    for (; i < n; i++) d[i] = 0;
    return d;
}

u64 parse_u64(const char *s)
{
    u64 v = 0;
    int base = 10;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) { base = 16; s += 2; }
    while (*s) {
        int d;
        char c = *s;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (base == 16 && c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else if (base == 16 && c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else break;
        v = v * (u64)base + (u64)d;
        s++;
    }
    return v;
}

/* ------------------------------------------------------------------ */
static void put_padded(char **out, usize *left, const char *s, usize len,
                       int width, int zero, int left_align)
{
    int pad = width - (int)len;
    if (pad < 0) pad = 0;
    if (!left_align) {
        while (pad-- > 0) {
            if (*left > 0) { **out = zero ? '0' : ' '; (*out)++; (*left)--; }
        }
    }
    while (len-- > 0) {
        if (*left > 0) { **out = *s; (*out)++; (*left)--; }
        s++;
    }
    if (left_align) {
        while (pad-- > 0) {
            if (*left > 0) { **out = ' '; (*out)++; (*left)--; }
        }
    }
}

static usize utoa_buf(u64 v, int base, int upper, char *tmp)
{
    const char *digits = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    char rev[32];
    usize n = 0, i = 0;
    if (v == 0) { tmp[0] = '0'; return 1; }
    while (v) { rev[n++] = digits[v % (u64)base]; v /= (u64)base; }
    while (n) tmp[i++] = rev[--n];
    return i;
}

int kvsnprintf(char *buf, usize size, const char *fmt, __builtin_va_list ap)
{
    char *out = buf;
    usize left = size ? size - 1 : 0;

    while (*fmt) {
        if (*fmt != '%') {
            if (left) { *out++ = *fmt; left--; }
            fmt++;
            continue;
        }
        fmt++;
        int zero = 0, left_align = 0, width = 0, is_long = 0;
        if (*fmt == '-') { left_align = 1; fmt++; }
        if (*fmt == '0') { zero = 1; fmt++; }
        while (*fmt >= '0' && *fmt <= '9') { width = width * 10 + (*fmt - '0'); fmt++; }
        while (*fmt == 'l') { is_long++; fmt++; }
        if (*fmt == 'z') { is_long = 2; fmt++; }

        char tmp[32];
        usize len = 0;
        switch (*fmt) {
        case 's': {
            const char *s = __builtin_va_arg(ap, const char *);
            if (!s) s = "(null)";
            usize l = strlen(s);
            put_padded(&out, &left, s, l, width, 0, left_align);
            break;
        }
        case 'c': {
            tmp[0] = (char)__builtin_va_arg(ap, int);
            put_padded(&out, &left, tmp, 1, width, 0, left_align);
            break;
        }
        case 'd':
        case 'i': {
            i64 v = is_long ? __builtin_va_arg(ap, i64) : (i64)__builtin_va_arg(ap, int);
            int neg = v < 0;
            u64 uv = neg ? (u64)(-v) : (u64)v;
            len = utoa_buf(uv, 10, 0, tmp);
            if (neg) {
                char t2[32];
                t2[0] = '-';
                memcpy(t2 + 1, tmp, len);
                memcpy(tmp, t2, len + 1);
                len++;
            }
            put_padded(&out, &left, tmp, len, width, zero, left_align);
            break;
        }
        case 'u': {
            u64 v = is_long ? __builtin_va_arg(ap, u64) : (u64)__builtin_va_arg(ap, u32);
            len = utoa_buf(v, 10, 0, tmp);
            put_padded(&out, &left, tmp, len, width, zero, left_align);
            break;
        }
        case 'x':
        case 'X': {
            u64 v = is_long ? __builtin_va_arg(ap, u64) : (u64)__builtin_va_arg(ap, u32);
            len = utoa_buf(v, 16, *fmt == 'X', tmp);
            put_padded(&out, &left, tmp, len, width, zero, left_align);
            break;
        }
        case 'p': {
            u64 v = (u64)__builtin_va_arg(ap, void *);
            tmp[0] = '0'; tmp[1] = 'x';
            len = 2 + utoa_buf(v, 16, 0, tmp + 2);
            put_padded(&out, &left, tmp, len, width, zero, left_align);
            break;
        }
        case '%':
            if (left) { *out++ = '%'; left--; }
            break;
        default:
            if (left) { *out++ = '%'; left--; }
            if (left && *fmt) { *out++ = *fmt; left--; }
            break;
        }
        if (*fmt) fmt++;
    }
    *out = 0;
    return (int)(out - buf);
}

int ksnprintf(char *buf, usize size, const char *fmt, ...)
{
    __builtin_va_list ap;
    __builtin_va_start(ap, fmt);
    int n = kvsnprintf(buf, size, fmt, ap);
    __builtin_va_end(ap);
    return n;
}
