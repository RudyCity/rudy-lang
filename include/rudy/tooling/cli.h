#ifndef RUDY_CLI_H
#define RUDY_CLI_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"
#include <stdbool.h>

#define MAX_CLI_WARN_OPTIONS 32
#define MAX_CLI_SCRIPT_ARGS 256

typedef struct {
    /* Interface options */
    const char* commandStr;         /* -c <cmd> / -e <code> */
    const char* moduleName;         /* -m <module> */
    const char* scriptFile;         /* <script.rdy / script.py> */
    bool readStdin;                 /* - (read code from stdin) */
    bool interactive;               /* -i (inspect interactively after run) */
    bool quiet;                     /* -q (quiet startup, no REPL banner) */
    int verbose;                    /* -v / -vv (verbose import/GC traces) */
    bool printVersion;              /* -V / --version */
    bool printFullVersion;          /* -VV (detailed build / compiler info) */
    bool printHelp;                 /* -h / --help / -? */
    bool printHelpEnv;              /* --help-env */
    bool printHelpXOptions;         /* --help-xoptions */
    bool printHelpAll;              /* --help-all */
    bool printSkills;               /* --skills */
    const char* skillQuery;         /* --skill <name> */

    /* Environment & optimization flags */
    int optimize;                   /* -O (level 1), -OO (level 2) */
    bool dontWriteBytecode;         /* -B (don't write .rdyc/.pyc files) */
    bool ignoreEnvironment;         /* -E (ignore RUDY and PYTHON env vars) */
    bool isolated;                  /* -I (isolated mode: implies -E and -s) */
    bool noUserSite;                /* -s (don't add user site dir to sys.path) */
    bool noSite;                    /* -S (don't imply import site on init) */
    bool unbuffered;                /* -u (unbuffered binary stdout/stderr) */
    int bytesWarning;               /* -b (1: warn), -bb (2: error) */
    bool skipFirstLine;             /* -x (skip first line of source file) */
    bool debug;                     /* -d (debug parser/runtime output) */
    bool dryRun;                    /* -n / --dry-run (syntax & compilation check only, do not execute) */
    bool strict;                    /* --strict (strict type and warning mode) */
    bool pythonMode;                /* --python (strict Python 3.15.2 dialect mode) */
    bool noInit;                    /* --no-init (skip default runtime init script) */
    bool noConfigInit;              /* --no-config-init (skip only ./rudy.config.rdy) */
    uint64_t maxInstructions;       /* --max-instructions <n> (0 = unlimited) */
    bool hasMaxInstructions;        /* whether --max-instructions was supplied */

    /* -X implementation options */
    bool xDev;                      /* -X dev (development mode) */
    bool xUtf8;                     /* -X utf8 (force UTF-8 OS I/O) */
    bool xShowRefCount;             /* -X showrefcount (print memory/heap stats at exit) */
    bool xTraceMalloc;              /* -X tracemalloc (trace heap allocations) */
    bool xImportTime;               /* -X importtime (profile module import duration) */
    bool xFaultHandler;             /* -X faulthandler (crash/fault handler) */
    bool xProfile;                  /* -X profile (VM profiler summary) */
    bool xJit;                      /* -X jit (force JIT tier) */
    bool xNoJit;                    /* -X no-jit (disable JIT tier) */

    /* Hash-based bytecode cache validation */
    const char* checkHashPycs;      /* --check-hash-based-pycs <default|always|never> */

    /* Warning options (-W) */
    int warnOptionCount;
    const char* warnOptions[MAX_CLI_WARN_OPTIONS];

    /* Script arguments forwarded to sys.argv */
    int scriptArgc;
    const char* scriptArgv[MAX_CLI_SCRIPT_ARGS];

    /* Full original argv */
    int origArgc;
    const char** origArgv;
} RudyCliOptions;

/* Initialize CLI options structure with default values. */
void initCliOptions(RudyCliOptions* opts);

/* Parse command line arguments into RudyCliOptions.
 * Returns 0 on success, 1 on exit with code 0 (e.g. --help/--version),
 * or -1 on parse error. */
int parseCliOptions(int argc, const char* argv[], RudyCliOptions* opts);

/* Set up the 'sys' standard module globals (sys.argv, sys.flags, sys.path,
 * sys.warnoptions, sys.dont_write_bytecode, sys.version_info, sys.orig_argv,
 * sys.executable, sys.implementation) based on parsed options. */
void setupSysModule(const RudyCliOptions* opts);

/* Execute the requested command, module, script, stdin, or interactive REPL.
 * Returns process exit code. */
int executeCli(const RudyCliOptions* opts);

/* Run the default runtime init script (RUDY_INIT env var, ~/.rudy/init.rdy,
 * or ./rudy.config.rdy). Skipped when opts->noInit or opts->isolat is set. */
void runDefaultInitScript(const RudyCliOptions* opts);

/* Print help text to stdout. */
void printCliHelp(bool showEnv, bool showX, bool showAll);
void printSubcommandHelp(const char* subcommand);

/* Print version text to stdout. */
void printCliVersion(bool verbose);

#endif /* RUDY_CLI_H */
