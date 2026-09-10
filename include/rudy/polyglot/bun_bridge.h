#ifndef RUDY_BUN_BRIDGE_H
#define RUDY_BUN_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// Check if Bun runtime / CLI is installed on host system
bool bunIsAvailable(void);

// Get Bun version string (e.g. "1.1.20" or "unavailable")
const char* bunGetVersion(void);

// Run a JavaScript / TypeScript script via Bun
int bunRun(const char* scriptPath, int argc, const char* argv[]);

// Install a package using `bun add <pkg>`
int bunInstall(const char* packageName);

// Build / bundle a project using `bun build <entry> --outfile <out>`
int bunBuild(const char* entryPoint, const char* outputPath);

// CLI handler for `rudy bun <args...>`
int handleBunCommand(int argc, const char* argv[]);

#ifdef __cplusplus
}
#endif

#endif // RUDY_BUN_BRIDGE_H
