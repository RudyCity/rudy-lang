#ifndef RUDY_CORE_UTF8_H
#define RUDY_CORE_UTF8_H

/* Unicode codepoints in UTF-8 strings; byte length remains ObjString.length.
 * A malformed sequence consumes one byte (never reads outside the buffer).
 * The strict Python lexer is responsible for rejecting malformed source text. */
#include <stdint.h>
#include <stddef.h>

static inline int rudyUtf8Span(const char* data, int remaining) {
    if (!data || remaining <= 0) return 0;
    const unsigned char* s = (const unsigned char*)data;
    unsigned char c = s[0];
    if (c < 0x80) return 1;
    if (c >= 0xC2 && c <= 0xDF && remaining >= 2 &&
        s[1] >= 0x80 && s[1] <= 0xBF) return 2;
    if (c >= 0xE0 && c <= 0xEF && remaining >= 3 &&
        s[1] >= 0x80 && s[1] <= 0xBF &&
        s[2] >= 0x80 && s[2] <= 0xBF &&
        !(c == 0xE0 && s[1] < 0xA0) &&
        !(c == 0xED && s[1] >= 0xA0)) return 3;
    if (c >= 0xF0 && c <= 0xF4 && remaining >= 4 &&
        s[1] >= 0x80 && s[1] <= 0xBF &&
        s[2] >= 0x80 && s[2] <= 0xBF &&
        s[3] >= 0x80 && s[3] <= 0xBF &&
        !(c == 0xF0 && s[1] < 0x90) &&
        !(c == 0xF4 && s[1] >= 0x90)) return 4;
    return 1;
}

static inline int64_t rudyUtf8Count(const char* data, int byteLen) {
    int64_t count = 0;
    for (int off = 0; off < byteLen;) {
        int span = rudyUtf8Span(data + off, byteLen - off);
        off += span;
        ++count;
    }
    return count;
}

static inline int rudyUtf8ByteOffset(const char* data, int byteLen, int64_t pos) {
    if (pos < 0) return -1;
    int off = 0;
    while (off < byteLen && pos > 0) {
        off += rudyUtf8Span(data + off, byteLen - off);
        --pos;
    }
    return pos == 0 ? off : -1;
}

#endif /* RUDY_CORE_UTF8_H */
