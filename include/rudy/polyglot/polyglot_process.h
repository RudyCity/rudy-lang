#ifndef RUDY_POLYGLOT_PROCESS_H
#define RUDY_POLYGLOT_PROCESS_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef popen
#define popen _popen
#endif
#ifndef pclose
#define pclose _pclose
#endif
#endif

static inline char* runProcessCapture(const char* command, int* outExitCode) {
    FILE* fp = popen(command, "r");
    if (!fp) {
        if (outExitCode) *outExitCode = -1;
        return NULL;
    }
    size_t capacity = 1024;
    size_t size = 0;
    char* buf = (char*)malloc(capacity);
    if (!buf) {
        pclose(fp);
        if (outExitCode) *outExitCode = -1;
        return NULL;
    }
    char chunk[256];
    while (fgets(chunk, sizeof(chunk), fp) != NULL) {
        size_t len = strlen(chunk);
        if (size + len + 1 >= capacity) {
            capacity = (size + len + 1) * 2;
            char* next = (char*)realloc(buf, capacity);
            if (!next) break;
            buf = next;
        }
        memcpy(buf + size, chunk, len);
        size += len;
        buf[size] = '\0';
    }
    int rc = pclose(fp);
    if (outExitCode) *outExitCode = rc;
    return buf;
}

#endif // RUDY_POLYGLOT_PROCESS_H
