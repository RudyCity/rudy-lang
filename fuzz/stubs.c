/* Link-time stubs for the fuzz build.
 *
 * fuzz/build.sh excludes tooling/main.c and tooling/repl.c (they provide the
 * standalone binary entry points and would collide with libFuzzer's main),
 * but cli.c, hot_reload.c, and react_native.c still reference their run/repl
 * helpers. The fuzz entry point only compiles source strings, so these paths
 * are unreachable; stub them so the link closes.
 */
#include "rudy/tooling/repl.h"

#include <stdbool.h>

void runFile(const char* path) { (void)path; }
void runFileWithOptions(const char* path, bool skipFirstLine) { (void)path; (void)skipFirstLine; }
void runStdin(bool skipFirstLine) { (void)skipFirstLine; }
void replWithOptions(bool quiet) { (void)quiet; }
