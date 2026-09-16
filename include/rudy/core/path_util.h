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

#include <string.h>

#ifdef _WIN32
#include <direct.h>
#define r_mkdir_dir(d) _mkdir(d)
#else
#include <sys/stat.h>
#include <sys/types.h>
#define r_mkdir_dir(d) mkdir(d, 0755)
#endif

static inline void ensureParentDir(const char* path) {
    if (!path) return;
    char dir[1024];
    strncpy(dir, path, sizeof(dir) - 1);
    dir[sizeof(dir) - 1] = '\0';
    char* lastSlash1 = strrchr(dir, '/');
    char* lastSlash2 = strrchr(dir, '\\');
    char* lastSlash = (lastSlash1 > lastSlash2) ? lastSlash1 : lastSlash2;
    if (lastSlash != NULL) {
        *lastSlash = '\0';
        for (char* p = dir; *p; p++) {
            if (*p == '/' || *p == '\\') {
                char c = *p;
                *p = '\0';
                if (strlen(dir) > 0 && !(strlen(dir) == 2 && dir[1] == ':')) {
                    r_mkdir_dir(dir);
                }
                *p = c;
            }
        }
        if (strlen(dir) > 0 && !(strlen(dir) == 2 && dir[1] == ':')) {
            r_mkdir_dir(dir);
        }
    }
}

#endif // RUDY_PATH_UTIL_H
