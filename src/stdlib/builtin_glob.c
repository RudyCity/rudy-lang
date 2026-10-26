#include "rudy/stdlib/builtin_internal.h"

// ============================================================================
// Rudy Standard Library: Filesystem Globbing Engine (Python-compatible glob)
// ============================================================================

static bool wildcardMatchInternal(const char* pattern, const char* str) {
    while (*pattern && *str) {
        if (*pattern == '*') {
            while (*(pattern + 1) == '*') pattern++;
            if (*(pattern + 1) == '\0') return true;
            while (*str) {
                if (wildcardMatchInternal(pattern + 1, str)) return true;
                str++;
            }
            return false;
        } else if (*pattern == '?') {
            pattern++;
            str++;
        } else if (*pattern == '[') {
            pattern++;
            bool match = false;
            bool invert = false;
            if (*pattern == '!' || *pattern == '^') {
                invert = true;
                pattern++;
            }
            while (*pattern && *pattern != ']') {
                if (*(pattern + 1) == '-' && *(pattern + 2) && *(pattern + 2) != ']') {
                    if (*str >= *pattern && *str <= *(pattern + 2)) match = true;
                    pattern += 3;
                } else {
                    if (*str == *pattern) match = true;
                    pattern++;
                }
            }
            if (*pattern == ']') pattern++;
            if (invert) match = !match;
            if (!match) return false;
            str++;
        } else {
            char p = *pattern;
            char s = *str;
            // Normalize slashes for comparison
            if (p == '\\') p = '/';
            if (s == '\\') s = '/';
            if (p != s) return false;
            pattern++;
            str++;
        }
    }
    while (*pattern == '*') pattern++;
    return *pattern == '\0' && *str == '\0';
}

#ifdef _WIN32

static void collectRecursive(const char* baseDir, const char* prefix, const char* fullPattern, ObjList* list) {
    char searchPath[MAX_PATH];
    snprintf(searchPath, sizeof(searchPath), "%s\\*", baseDir);

    WIN32_FIND_DATAA fd;
    HANDLE hFind = FindFirstFileA(searchPath, &fd);
    if (hFind == INVALID_HANDLE_VALUE) return;

    do {
        if (strcmp(fd.cFileName, ".") == 0 || strcmp(fd.cFileName, "..") == 0) continue;

        char currentRel[MAX_PATH];
        if (strlen(prefix) > 0) {
            snprintf(currentRel, sizeof(currentRel), "%s/%s", prefix, fd.cFileName);
        } else {
            snprintf(currentRel, sizeof(currentRel), "%s", fd.cFileName);
        }

        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            char subDir[MAX_PATH];
            snprintf(subDir, sizeof(subDir), "%s\\%s", baseDir, fd.cFileName);
            collectRecursive(subDir, currentRel, fullPattern, list);
        } else {
            if (wildcardMatchInternal(fullPattern, currentRel) ||
                wildcardMatchInternal(fullPattern, fd.cFileName)) {
                listAppend(list, OBJ_VAL(copyString(currentRel, (int)strlen(currentRel))));
            }
        }
    } while (FindNextFileA(hFind, &fd));

    FindClose(hFind);
}

static void globCollect(const char* pattern, bool recursive, ObjList* list) {
    // Check if pattern requests recursive matching
    bool hasDoubleStar = (strstr(pattern, "**") != NULL);
    if (recursive || hasDoubleStar) {
        // Find base root directory before any wildcard
        char rootDir[MAX_PATH] = ".";
        const char* firstWild = pattern;
        while (*firstWild && *firstWild != '*' && *firstWild != '?' && *firstWild != '[') {
            firstWild++;
        }
        if (firstWild != pattern) {
            const char* slash = firstWild;
            while (slash > pattern && *slash != '/' && *slash != '\\') slash--;
            if (*slash == '/' || *slash == '\\') {
                int len = (int)(slash - pattern);
                if (len < MAX_PATH) {
                    strncpy(rootDir, pattern, len);
                    rootDir[len] = '\0';
                }
            }
        }
        const char* prefix = (strcmp(rootDir, ".") == 0) ? "" : rootDir;
        collectRecursive(rootDir, prefix, pattern, list);
        return;
    }

    // Standard non-recursive globbing
    // Extract directory prefix if present
    char dirPrefix[MAX_PATH] = {0};
    const char* lastSlash = NULL;
    for (const char* c = pattern; *c; c++) {
        if (*c == '/' || *c == '\\') lastSlash = c;
    }

    if (lastSlash != NULL) {
        int pLen = (int)(lastSlash - pattern + 1);
        if (pLen < (int)sizeof(dirPrefix)) {
            strncpy(dirPrefix, pattern, pLen);
            dirPrefix[pLen] = '\0';
        }
    }

    WIN32_FIND_DATAA fd;
    HANDLE hFind = FindFirstFileA(pattern, &fd);
    if (hFind != INVALID_HANDLE_VALUE) {
        do {
            if (strcmp(fd.cFileName, ".") != 0 && strcmp(fd.cFileName, "..") != 0) {
                char fullMatch[MAX_PATH * 2];
                if (strlen(dirPrefix) > 0) {
                    snprintf(fullMatch, sizeof(fullMatch), "%s%s", dirPrefix, fd.cFileName);
                } else {
                    snprintf(fullMatch, sizeof(fullMatch), "%s", fd.cFileName);
                }
                listAppend(list, OBJ_VAL(copyString(fullMatch, (int)strlen(fullMatch))));
            }
        } while (FindNextFileA(hFind, &fd));
        FindClose(hFind);
    }
}

#else

static void collectRecursivePosix(const char* baseDir, const char* prefix, const char* fullPattern, ObjList* list) {
    DIR* dir = opendir(baseDir);
    if (!dir) return;

    struct dirent* entry;
    while ((entry = readdir(dir)) != NULL) {
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) continue;

        char currentRel[1024];
        if (strlen(prefix) > 0) {
            snprintf(currentRel, sizeof(currentRel), "%s/%s", prefix, entry->d_name);
        } else {
            snprintf(currentRel, sizeof(currentRel), "%s", entry->d_name);
        }

        char subPath[1024];
        snprintf(subPath, sizeof(subPath), "%s/%s", baseDir, entry->d_name);

        struct stat st;
        if (stat(subPath, &st) == 0 && S_ISDIR(st.st_mode)) {
            collectRecursivePosix(subPath, currentRel, fullPattern, list);
        } else {
            if (wildcardMatchInternal(fullPattern, currentRel) ||
                wildcardMatchInternal(fullPattern, entry->d_name)) {
                listAppend(list, OBJ_VAL(copyString(currentRel, (int)strlen(currentRel))));
            }
        }
    }
    closedir(dir);
}

static void globCollect(const char* pattern, bool recursive, ObjList* list) {
    bool hasDoubleStar = (strstr(pattern, "**") != NULL);
    if (recursive || hasDoubleStar) {
        char rootDir[1024] = ".";
        const char* firstWild = pattern;
        while (*firstWild && *firstWild != '*' && *firstWild != '?' && *firstWild != '[') {
            firstWild++;
        }
        if (firstWild != pattern) {
            const char* slash = firstWild;
            while (slash > pattern && *slash != '/') slash--;
            if (*slash == '/') {
                int len = (int)(slash - pattern);
                if (len < (int)sizeof(rootDir)) {
                    strncpy(rootDir, pattern, len);
                    rootDir[len] = '\0';
                }
            }
        }
        const char* prefix = (strcmp(rootDir, ".") == 0) ? "" : rootDir;
        collectRecursivePosix(rootDir, prefix, pattern, list);
        return;
    }

    glob_t globbuf;
    if (glob(pattern, 0, NULL, &globbuf) == 0) {
        for (size_t i = 0; i < globbuf.gl_pathc; i++) {
            listAppend(list, OBJ_VAL(copyString(globbuf.gl_pathv[i], (int)strlen(globbuf.gl_pathv[i]))));
        }
        globfree(&globbuf);
    }
}

#endif

// glob.glob(pattern, recursive=False)
static Value globGlobNative(int argCount, Value* args) {
    ObjList* list = newList();
    push(OBJ_VAL(list));
    if (argCount >= 1 && IS_STRING(args[0])) {
        const char* pat = AS_CSTRING(args[0]);
        bool recursive = (argCount >= 2 && IS_BOOL(args[1])) ? AS_BOOL(args[1]) : false;
        globCollect(pat, recursive, list);
    }
    pop();
    return OBJ_VAL(list);
}

// glob.iglob(pattern, recursive=False)
static Value globIglobNative(int argCount, Value* args) {
    // In Rudy dynamic runtime, returns list compatible with for-in loops
    return globGlobNative(argCount, args);
}

// glob.escape(pathname)
static Value globEscapeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("glob.escape() requires a string pathname.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    // Worst case: every char needs escaping: 3x
    size_t cap = (size_t)str->length * 3 + 1;
    char* buf = (char*)malloc(cap);
    if (!buf) return args[0];

    size_t pos = 0;
    for (int i = 0; i < str->length; i++) {
        char c = objStringChars(str)[i];
        if (c == '*' || c == '?' || c == '[') {
            buf[pos++] = '[';
            buf[pos++] = c;
            buf[pos++] = ']';
        } else {
            buf[pos++] = c;
        }
    }
    buf[pos] = '\0';
    ObjString* res = copyString(buf, (int)pos);
    free(buf);
    return OBJ_VAL(res);
}

void registerBuiltinGlob(void) {
    ObjModule* globMod = getOrCreateModule("glob");
    defineNativeInTable(&globMod->globals, "glob", globGlobNative, -1);
    defineNativeInTable(&globMod->globals, "iglob", globIglobNative, -1);
    defineNativeInTable(&globMod->globals, "escape", globEscapeNative, 1);
}
