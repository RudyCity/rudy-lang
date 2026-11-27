/* cli_init.c — Default Runtime Init Script loader (v7.198.0)
 *
 * Separated from cli.c to respect the strict 1,000-LOC ceiling per source
 * file.  This module owns one public function:
 *
 *   void runDefaultInitScript(const RudyCliOptions* opts)
 *
 * which is declared in rudy/tooling/cli.h and called once from executeCli()
 * after setupSysModule() but before any REPL / script / -c execution.
 *
 * Search order (first match wins):
 *   1. $RUDY_INIT env var — absolute path to any .rdy file
 *   2. Per-user init file:
 *        Windows : %APPDATA%\rudy\init.rdy
 *        Unix    : ~/.rudy/init.rdy
 *   3. ./rudy.config.rdy  (current working directory)
 *
 * All failures are non-fatal; a warning is printed to stderr if the init
 * script itself generates a compile- or runtime error.
 */
#include "rudy/tooling/cli.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------------------
 * executeInitFile — read, compile, and run a single .rdy init file.
 * Returns silently on any I/O or allocation failure (non-fatal).
 * ---------------------------------------------------------------------------*/
static void executeInitFile(const char* path) {
    FILE* f = fopen(path, "rb");
    if (f == NULL) return;

    fseek(f, 0L, SEEK_END);
    long szSigned = ftell(f);
    rewind(f);
    if (szSigned <= 0) { fclose(f); return; }

    size_t sz = (size_t)szSigned;
    char* src = (char*)malloc(sz + 1);
    if (src == NULL) { fclose(f); return; }

    size_t got = fread(src, 1, sz, f);
    src[got] = '\0';
    fclose(f);

    /* B-7: say which init file ran. A startup script executes arbitrary code, so
     * an operator must be able to see where it came from (stderr keeps stdout
     * of the user program clean). */
    fprintf(stderr, "[rudy] init script: %s\n", path);

    InterpretResult res = interpret(src);
    free(src);

    if (res == INTERPRET_COMPILE_ERROR || res == INTERPRET_RUNTIME_ERROR) {
        fprintf(stderr, "[rudy] Warning: init script '%s' failed.\n", path);
    }
}

/* ---------------------------------------------------------------------------
 * runDefaultInitScript — public entry point.
 *
 * Skipped entirely when:
 *   - opts->noInit   (--no-init flag)
 *   - opts->isolated (-I flag, which also implies -E)
 *   - opts->dryRun   (-n / --dry-run: check only, never execute)
 * The $RUDY_INIT lookup is additionally skipped when:
 *   - opts->ignoreEnvironment (-E flag)
 * ---------------------------------------------------------------------------*/
void runDefaultInitScript(const RudyCliOptions* opts) {
    /* Honour --no-init, -I (isolated mode) and --dry-run.
     * FIX-05: a syntax check must not execute anything, so --dry-run skips the
     * init script here as well (belt and braces with the call site). */
    if (opts != NULL && (opts->noInit || opts->isolated || opts->dryRun)) return;

    /* 1. $RUDY_INIT environment variable (skipped under -E / -I) */
    bool ignoreEnv = (opts != NULL && (opts->ignoreEnvironment || opts->isolated));
    if (!ignoreEnv) {
        const char* envPath = getenv("RUDY_INIT");
        if (envPath != NULL && envPath[0] != '\0') {
            executeInitFile(envPath);
            return;  /* env override takes full precedence */
        }
    }

    /* 2. Per-user init file */
    char userInit[512];
    userInit[0] = '\0';
#if defined(_WIN32) || defined(_WIN64)
    const char* appData = getenv("APPDATA");
    if (appData != NULL && appData[0] != '\0') {
        snprintf(userInit, sizeof(userInit), "%s\\rudy\\init.rdy", appData);
    }
#else
    const char* homeDir = getenv("HOME");
    if (homeDir != NULL && homeDir[0] != '\0') {
        snprintf(userInit, sizeof(userInit), "%s/.rudy/init.rdy", homeDir);
    }
#endif
    if (userInit[0] != '\0') {
        FILE* probe = fopen(userInit, "rb");
        if (probe != NULL) {
            fclose(probe);
            executeInitFile(userInit);
            return;
        }
    }

    /* 3. ./rudy.config.rdy in the current working directory.
     * B-7: this is the only init source that comes from whatever directory the
     * interpreter happens to be started in, so it can be switched off without
     * giving up $RUDY_INIT or the per-user init file. A default-flip to opt-in
     * would break existing setups and needs a MAJOR release decision; the
     * opt-out (flag or env) plus the printed path is the compatible step. */
    {
        if (opts != NULL && opts->noConfigInit) return;
        if (getenv("RUDY_NO_CONFIG_INIT") != NULL) return;
        FILE* probe = fopen("rudy.config.rdy", "rb");
        if (probe != NULL) {
            fclose(probe);
            executeInitFile("rudy.config.rdy");
        }
    }
}
