#include "rudy/hot_reload.h"
#include "rudy/repl.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <windows.h>
#define SLEEP_MS(ms) Sleep(ms)
#else
#include <unistd.h>
#define SLEEP_MS(ms) usleep((ms) * 1000)
#endif

static time_t getFileModTime(const char* path) {
    struct stat st;
    if (stat(path, &st) == 0) {
        return st.st_mtime;
    }
    return 0;
}

void initHotReload(void) {
    // Initialization hook
}

void freeHotReload(void) {
    // Cleanup hook
}

int runDevServer(const char* filePath, bool isMobile, int maxReloads) {
    if (!filePath) {
        fprintf(stderr, "[FAST REFRESH] Error: No file specified.\n");
        return 1;
    }

    printf("==================================================================\n");
    printf("   RudyLang Live Fast Refresh & Hot-Reloading Dev Server         \n");
    printf("==================================================================\n");
    printf("  - Watching File : %s\n", filePath);
    printf("  - Mode          : %s\n", isMobile ? "Mobile UI (Flutter / React Native)" : "Standard Runtime");
    printf("  - Status        : Active (Press Ctrl+C to stop)\n\n");

    time_t lastMod = getFileModTime(filePath);
    runFile(filePath);

    int reloads = 0;
    while (maxReloads <= 0 || reloads < maxReloads) {
        SLEEP_MS(250);
        time_t currentMod = getFileModTime(filePath);
        if (currentMod > lastMod) {
            lastMod = currentMod;
            reloads++;
            printf("\n[FAST REFRESH] Change detected! Re-compiling & hot-reloading...\n");
            runFile(filePath);
            printf("[FAST REFRESH] Reload complete! (Cycle #%d)\n", reloads);
        }
        if (maxReloads > 0 && reloads >= maxReloads) break;
    }

    return 0;
}

Value createHotReloadModule(void) {
    ObjDict* mod = newDict();
    push(OBJ_VAL(mod));

    dictSet(mod, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("hot_reload", 10)));
    dictSet(mod, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("1.0.0", 5)));

    return pop();
}
