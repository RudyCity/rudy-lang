#ifndef RUDY_HOT_RELOAD_H
#define RUDY_HOT_RELOAD_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Live Fast Refresh & Hot-Reloading Development Server
// =============================================================================

void initHotReload(void);
void freeHotReload(void);

// Run live development watcher on target script
int runDevServer(const char* filePath, bool isMobile, int maxReloads);
int handlePmCommand(int argc, const char* argv[]);

// Factory function returning hot_reload module dictionary
Value createHotReloadModule(void);

#ifdef __cplusplus
}
#endif

#endif // RUDY_HOT_RELOAD_H
