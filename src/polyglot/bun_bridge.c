#include "rudy/polyglot/bun_bridge.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#include <process.h>
#else
#include <unistd.h>
#include <sys/wait.h>
#endif

static bool bunChecked = false;
static bool bunAvailable = false;
static char bunVersionStr[64] = "unavailable";

static void checkBun(void) {
    if (bunChecked) return;
    bunChecked = true;

#ifdef _WIN32
    FILE* pipe = _popen("bun --version 2>nul", "r");
#else
    FILE* pipe = popen("bun --version 2>/dev/null", "r");
#endif
    if (pipe) {
        char buf[64];
        if (fgets(buf, sizeof(buf), pipe)) {
            size_t len = strlen(buf);
            while (len > 0 && (buf[len - 1] == '\r' || buf[len - 1] == '\n')) {
                buf[--len] = '\0';
            }
            if (len > 0) {
                bunAvailable = true;
                snprintf(bunVersionStr, sizeof(bunVersionStr), "bun-%s", buf);
            }
        }
#ifdef _WIN32
        _pclose(pipe);
#else
        pclose(pipe);
#endif
    }
}

bool bunIsAvailable(void) {
    checkBun();
    return bunAvailable;
}

const char* bunGetVersion(void) {
    checkBun();
    return bunVersionStr;
}

static bool isSafeBunArg(const char* s) {
    if (!s) return false;
    for (size_t i = 0; s[i] != '\0'; i++) {
        char c = s[i];
        if (c == ';' || c == '&' || c == '|' || c == '`' || c == '$' || c == '>' || c == '<' || c == '\n' || c == '\r') {
            return false;
        }
    }
    return true;
}

int bunRun(const char* scriptPath, int argc, const char* argv[]) {
    (void)argc; (void)argv;
    if (!scriptPath || !isSafeBunArg(scriptPath)) return 1;
    char cmd[2048];
    snprintf(cmd, sizeof(cmd), "bun run \"%s\"", scriptPath);
    return system(cmd);
}

int bunInstall(const char* packageName) {
    char cmd[1024];
    if (packageName && strlen(packageName) > 0) {
        if (!isSafeBunArg(packageName)) {
            fprintf(stderr, "[RUDY BUN] Error: Unsafe package name '%s'.\n", packageName);
            return 1;
        }
        printf("[RUDY BUN] Installing npm package: %s\n", packageName);
        snprintf(cmd, sizeof(cmd), "bun add %s", packageName);
    } else {
        printf("[RUDY BUN] Installing dependencies via Bun...\n");
        snprintf(cmd, sizeof(cmd), "bun install");
    }
    return system(cmd);
}

int bunBuild(const char* entryPoint, const char* outputPath) {
    if (!entryPoint || !isSafeBunArg(entryPoint)) return 1;
    if (outputPath && !isSafeBunArg(outputPath)) return 1;
    char cmd[2048];
    if (outputPath) {
        snprintf(cmd, sizeof(cmd), "bun build \"%s\" --outfile \"%s\"", entryPoint, outputPath);
    } else {
        snprintf(cmd, sizeof(cmd), "bun build \"%s\"", entryPoint);
    }
    printf("[RUDY BUN] Building bundle: %s -> %s\n", entryPoint, outputPath ? outputPath : "stdout");
    return system(cmd);
}

int handleBunCommand(int argc, const char* argv[]) {
    if (argc < 3) {
        printf("Rudy Bun Package & Bundler Integration\n");
        printf("Version: %s (System Bun: %s)\n\n", RUDY_VERSION, bunGetVersion());
        printf("Usage:\n");
        printf("  rudy bun add <package>        Install an npm package with Bun\n");
        printf("  rudy bun install              Install all dependencies from package.json\n");
        printf("  rudy bun run <script.ts|js>   Run script with Bun native runtime\n");
        printf("  rudy bun build <entry> -o <out> Bundle TypeScript/JS to single file\n");
        return 0;
    }

    const char* sub = argv[2];
    if (strcmp(sub, "add") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Usage: rudy bun add <package_name>\n");
            return 1;
        }
        return bunInstall(argv[3]);
    } else if (strcmp(sub, "install") == 0 || strcmp(sub, "i") == 0) {
        return bunInstall(NULL);
    } else if (strcmp(sub, "run") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Usage: rudy bun run <script>\n");
            return 1;
        }
        return bunRun(argv[3], argc - 4, argv + 4);
    } else if (strcmp(sub, "build") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Usage: rudy bun build <entry> [-o <out>]\n");
            return 1;
        }
        const char* entry = argv[3];
        const char* out = (argc >= 6 && strcmp(argv[4], "-o") == 0) ? argv[5] : "dist/bundle.js";
        return bunBuild(entry, out);
    } else {
        // Forward generic command: bun <argv[2]...>
        char cmd[4096];
        int pos = snprintf(cmd, sizeof(cmd), "bun");
        for (int i = 2; i < argc && pos < (int)sizeof(cmd) - 10; i++) {
            pos += snprintf(cmd + pos, sizeof(cmd) - pos, " \"%s\"", argv[i]);
        }
        return system(cmd);
    }
}
