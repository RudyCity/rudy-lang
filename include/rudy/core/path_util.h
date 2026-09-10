#ifndef RUDY_PATH_UTIL_H
#define RUDY_PATH_UTIL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

static inline bool isSafePath(const char* s) {
    if (!s) return false;
    for (size_t i = 0; s[i] != '\0'; i++) {
        char c = s[i];
        if (c == ';' || c == '&' || c == '|' || c == '`' || c == '$' || c == '>' || c == '<' || c == '\n' || c == '\r') {
            return false;
        }
    }
    return true;
}

static inline bool fileExists(const char* path) {
    if (!path) return false;
    FILE* fp = fopen(path, "rb");
    if (fp) {
        fclose(fp);
        return true;
    }
    return false;
}

#endif // RUDY_PATH_UTIL_H
