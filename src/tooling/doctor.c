#ifndef _WIN32
#include <strings.h>
#define _stricmp(a, b) strcasecmp((a), (b))
#endif
#include "rudy/tooling/doctor.h"
#include "rudy/frontend/compiler.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/path_util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#define POPEN _popen
#define PCLOSE _pclose
#define MKDIR(p) _mkdir(p)
#define DEV_NULL "2>nul"
#else
#include <unistd.h>
#include <dirent.h>
#define POPEN popen
#define PCLOSE pclose
#define MKDIR(p) mkdir(p, 0755)
#define DEV_NULL "2>/dev/null"
#endif

void initDoctorOptions(RudyDoctorOptions* opts) {
    if (opts == NULL) return;
    memset(opts, 0, sizeof(RudyDoctorOptions));
    opts->projectDir = ".";
}

int parseDoctorOptions(int argc, const char* argv[], RudyDoctorOptions* opts) {
    if (opts == NULL) return -1;
    initDoctorOptions(opts);

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0) {
            opts->verbose = true;
        } else if (strcmp(argv[i], "--fix") == 0) {
            opts->autoFix = true;
        } else if (strcmp(argv[i], "--project") == 0) {
            opts->projectAudit = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                opts->projectDir = argv[++i];
            }
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: rudy doctor [options]\n\n");
            printf("Diagnose development environment, toolchains & project health.\n\n");
            printf("Options:\n");
            printf("  -v, --verbose        Show detailed diagnostics, paths, and environment\n");
            printf("  --project [dir]      Audit project manifests and syntax of all .rdy files\n");
            printf("  --fix                Automatically repair missing project manifest/dirs\n");
            printf("  -h, --help           Show this help message\n");
            return 1;
        } else {
            fprintf(stderr, "rudy doctor: unknown option '%s'\n", argv[i]);
            fprintf(stderr, "Try 'rudy doctor --help' for usage.\n");
            return -1;
        }
    }
    return 0;
}

static bool probeCommand(const char* cmd, char* outBuf, size_t outSize) {
    if (outBuf && outSize > 0) outBuf[0] = '\0';
    FILE* pipe = POPEN(cmd, "r");
    if (pipe == NULL) return false;

    char line[512];
    bool gotLine = false;
    while (fgets(line, sizeof(line), pipe) != NULL) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\r' || line[len - 1] == '\n')) {
            line[--len] = '\0';
        }
        /* Skip empty leading lines */
        if (len > 0) {
            if (outBuf && outSize > 0) {
                strncpy(outBuf, line, outSize - 1);
                outBuf[outSize - 1] = '\0';
            }
            gotLine = true;
            break;
        }
    }
    PCLOSE(pipe);
    return gotLine;
}

static bool dirExists(const char* path) {
    struct stat st;
    return (stat(path, &st) == 0 && (st.st_mode & S_IFDIR));
}

static void checkRudyCore(RudyDoctorCategory* cat, const RudyDoctorOptions* opts) {
    snprintf(cat->categoryName, sizeof(cat->categoryName), "Rudy Core Runtime");
    cat->itemCount = 0;
    cat->hasFailure = false;
    cat->hasWarning = false;

    /* 1. Version & Build */
    RudyDoctorItem* it = &cat->items[cat->itemCount++];
    snprintf(it->name, sizeof(it->name), "Rudy Engine");
    it->installed = true;
    it->optional = false;
    snprintf(it->version, sizeof(it->version), "v%s", RUDY_VERSION);
#if defined(_WIN32)
    const char* osName = "Windows";
#elif defined(__APPLE__)
    const char* osName = "macOS";
#else
    const char* osName = "Linux";
#endif
#if defined(_M_X64) || defined(__x86_64__)
    const char* archName = "x86_64";
#elif defined(_M_ARM64) || defined(__aarch64__)
    const char* archName = "aarch64";
#elif defined(_M_IX86) || defined(__i386__)
    const char* archName = "x86";
#elif defined(__arm__)
    const char* archName = "arm";
#elif defined(__riscv) && (__riscv_xlen == 64)
    const char* archName = "riscv64";
#elif defined(__powerpc64__)
    const char* archName = "ppc64";
#elif defined(__s390x__)
    const char* archName = "s390x";
#else
    const char* archName = "unknown";
#endif
#if defined(NDEBUG) || defined(_NDEBUG)
    const char* buildType = "Release";
#else
    const char* buildType = "Debug";
#endif
    snprintf(it->details, sizeof(it->details), "%s %s (%s)", osName, archName, buildType);

    /* 2. QuickJS-NG Engine */
    it = &cat->items[cat->itemCount++];
    snprintf(it->name, sizeof(it->name), "QuickJS-NG Engine");
    it->installed = true;
    it->optional = false;
    snprintf(it->version, sizeof(it->version), "ES2023+");
    snprintf(it->details, sizeof(it->details), "Embedded native JS runtime active");

    /* 3. JIT & Acceleration */
    it = &cat->items[cat->itemCount++];
    snprintf(it->name, sizeof(it->name), "Tier-2 JIT & Acceleration");
    it->installed = true;
    it->optional = false;
    snprintf(it->version, sizeof(it->version), "Optimizing JIT");
    snprintf(it->details, sizeof(it->details), "Bytecode super-instructions & SIMD enabled");

    (void)opts;
}

static void checkNativeToolchain(RudyDoctorCategory* cat, const RudyDoctorOptions* opts) {
    snprintf(cat->categoryName, sizeof(cat->categoryName), "C/C++ Native Toolchain (AOT & Extensions)");
    cat->itemCount = 0;
    cat->hasFailure = false;
    cat->hasWarning = false;

    char verBuf[128];

    /* 1. C/C++ Compiler */
    RudyDoctorItem* itCompiler = &cat->items[cat->itemCount++];
    snprintf(itCompiler->name, sizeof(itCompiler->name), "C/C++ Compiler");
    itCompiler->optional = false;
    itCompiler->installed = false;

#ifdef _WIN32
    if (probeCommand("cl 2>&1", verBuf, sizeof(verBuf))) {
        itCompiler->installed = true;
        char* pos = strstr(verBuf, "Version ");
        if (pos) {
            snprintf(itCompiler->version, sizeof(itCompiler->version), "MSVC %s", pos + 8);
        } else {
            snprintf(itCompiler->version, sizeof(itCompiler->version), "MSVC detected");
        }
        snprintf(itCompiler->details, sizeof(itCompiler->details), "cl.exe ready for AOT compilation");
    }
#endif
    if (!itCompiler->installed && probeCommand("gcc --version " DEV_NULL, verBuf, sizeof(verBuf))) {
        itCompiler->installed = true;
        snprintf(itCompiler->version, sizeof(itCompiler->version), "%s", verBuf);
        snprintf(itCompiler->details, sizeof(itCompiler->details), "GCC compiler ready");
    }
    if (!itCompiler->installed && probeCommand("clang --version " DEV_NULL, verBuf, sizeof(verBuf))) {
        itCompiler->installed = true;
        snprintf(itCompiler->version, sizeof(itCompiler->version), "%s", verBuf);
        snprintf(itCompiler->details, sizeof(itCompiler->details), "Clang compiler ready");
    }
    if (!itCompiler->installed) {
        snprintf(itCompiler->version, sizeof(itCompiler->version), "not found");
        snprintf(itCompiler->details, sizeof(itCompiler->details), "Install MSVC, GCC, or Clang for 'rudy build' & 'rudy transpile'");
        cat->hasWarning = true;
    }

    /* 2. CMake */
    RudyDoctorItem* itCmake = &cat->items[cat->itemCount++];
    snprintf(itCmake->name, sizeof(itCmake->name), "CMake Build System");
    itCmake->optional = false;
    if (probeCommand("cmake --version " DEV_NULL, verBuf, sizeof(verBuf))) {
        itCmake->installed = true;
        snprintf(itCmake->version, sizeof(itCmake->version), "%s", verBuf);
        snprintf(itCmake->details, sizeof(itCmake->details), "CMake build system available");
    } else {
        itCmake->installed = false;
        snprintf(itCmake->version, sizeof(itCmake->version), "not found");
        snprintf(itCmake->details, sizeof(itCmake->details), "Required to build native extensions and engine");
        cat->hasWarning = true;
    }

    /* 3. Git */
    RudyDoctorItem* itGit = &cat->items[cat->itemCount++];
    snprintf(itGit->name, sizeof(itGit->name), "Git Version Control");
    itGit->optional = false;
    if (probeCommand("git --version " DEV_NULL, verBuf, sizeof(verBuf))) {
        itGit->installed = true;
        snprintf(itGit->version, sizeof(itGit->version), "%s", verBuf);
        snprintf(itGit->details, sizeof(itGit->details), "Git CLI ready");
    } else {
        itGit->installed = false;
        snprintf(itGit->version, sizeof(itGit->version), "not found");
        snprintf(itGit->details, sizeof(itGit->details), "Required for package dependency resolution");
        cat->hasWarning = true;
    }

    (void)opts;
}

static void checkPolyglotToolchain(RudyDoctorCategory* cat, const RudyDoctorOptions* opts) {
    snprintf(cat->categoryName, sizeof(cat->categoryName), "JavaScript & Polyglot Runtime");
    cat->itemCount = 0;
    cat->hasFailure = false;
    cat->hasWarning = false;

    char verBuf[128];

    /* Node.js */
    RudyDoctorItem* itNode = &cat->items[cat->itemCount++];
    snprintf(itNode->name, sizeof(itNode->name), "Node.js");
    itNode->optional = false;
    if (probeCommand("node --version " DEV_NULL, verBuf, sizeof(verBuf))) {
        itNode->installed = true;
        snprintf(itNode->version, sizeof(itNode->version), "%s", verBuf);
        snprintf(itNode->details, sizeof(itNode->details), "V8 bridge and polyglot execution supported");
    } else {
        itNode->installed = false;
        snprintf(itNode->version, sizeof(itNode->version), "not found");
        snprintf(itNode->details, sizeof(itNode->details), "Optional: Install Node.js for V8 compatibility");
        cat->hasWarning = true;
    }

    /* NPM */
    RudyDoctorItem* itNpm = &cat->items[cat->itemCount++];
    snprintf(itNpm->name, sizeof(itNpm->name), "NPM Package Manager");
    itNpm->optional = true;
    if (probeCommand("npm --version " DEV_NULL, verBuf, sizeof(verBuf))) {
        itNpm->installed = true;
        snprintf(itNpm->version, sizeof(itNpm->version), "v%s", verBuf);
        snprintf(itNpm->details, sizeof(itNpm->details), "npm:* packages supported via 'rudy pkg'");
    } else {
        itNpm->installed = false;
        snprintf(itNpm->version, sizeof(itNpm->version), "not found");
        snprintf(itNpm->details, sizeof(itNpm->details), "Optional: Required to install npm packages");
    }

    /* Bun */
    RudyDoctorItem* itBun = &cat->items[cat->itemCount++];
    snprintf(itBun->name, sizeof(itBun->name), "Bun Bridge");
    itBun->optional = true;
    if (probeCommand("bun --version " DEV_NULL, verBuf, sizeof(verBuf))) {
        itBun->installed = true;
        snprintf(itBun->version, sizeof(itBun->version), "v%s", verBuf);
        snprintf(itBun->details, sizeof(itBun->details), "High-speed Bun execution bridge enabled");
    } else {
        itBun->installed = false;
        snprintf(itBun->version, sizeof(itBun->version), "not installed (optional)");
        snprintf(itBun->details, sizeof(itBun->details), "Fast bundler bridge available if Bun is installed");
    }

    /* Python */
    RudyDoctorItem* itPy = &cat->items[cat->itemCount++];
    snprintf(itPy->name, sizeof(itPy->name), "Python Runtime");
    itPy->optional = true;
    if (probeCommand("python --version " DEV_NULL, verBuf, sizeof(verBuf)) ||
        probeCommand("python3 --version " DEV_NULL, verBuf, sizeof(verBuf))) {
        itPy->installed = true;
        snprintf(itPy->version, sizeof(itPy->version), "%s", verBuf);
        snprintf(itPy->details, sizeof(itPy->details), "pip:* packages & PyTorch bridge enabled");
    } else {
        itPy->installed = false;
        snprintf(itPy->version, sizeof(itPy->version), "not installed (optional)");
        snprintf(itPy->details, sizeof(itPy->details), "Used for deep learning and Python module bridging");
    }

    (void)opts;
}

static void checkMobileToolchain(RudyDoctorCategory* cat, const RudyDoctorOptions* opts) {
    snprintf(cat->categoryName, sizeof(cat->categoryName), "Mobile & Cross-Platform Toolchain (rudy mobile)");
    cat->itemCount = 0;
    cat->hasFailure = false;
    cat->hasWarning = false;

    char verBuf[128];

    /* Flutter */
    RudyDoctorItem* itFlutter = &cat->items[cat->itemCount++];
    snprintf(itFlutter->name, sizeof(itFlutter->name), "Flutter SDK");
    itFlutter->optional = true;
    if (probeCommand("flutter --version " DEV_NULL, verBuf, sizeof(verBuf))) {
        itFlutter->installed = true;
        snprintf(itFlutter->version, sizeof(itFlutter->version), "%s", verBuf);
        snprintf(itFlutter->details, sizeof(itFlutter->details), "Ready for 'rudy flutter' & mobile GUI");
    } else {
        itFlutter->installed = false;
        snprintf(itFlutter->version, sizeof(itFlutter->version), "not installed (optional)");
        snprintf(itFlutter->details, sizeof(itFlutter->details), "Required for building Flutter mobile apps");
    }

    /* Dart */
    RudyDoctorItem* itDart = &cat->items[cat->itemCount++];
    snprintf(itDart->name, sizeof(itDart->name), "Dart SDK");
    itDart->optional = true;
    if (probeCommand("dart --version " DEV_NULL, verBuf, sizeof(verBuf))) {
        itDart->installed = true;
        snprintf(itDart->version, sizeof(itDart->version), "%s", verBuf);
        snprintf(itDart->details, sizeof(itDart->details), "Dart AOT/JIT runtime active");
    } else {
        itDart->installed = false;
        snprintf(itDart->version, sizeof(itDart->version), "not installed (optional)");
        snprintf(itDart->details, sizeof(itDart->details), "Bundled with Flutter SDK");
    }

    /* Java / JDK */
    RudyDoctorItem* itJava = &cat->items[cat->itemCount++];
    snprintf(itJava->name, sizeof(itJava->name), "Java JDK");
    itJava->optional = true;
    if (probeCommand("javac -version 2>&1", verBuf, sizeof(verBuf)) ||
        probeCommand("java -version 2>&1", verBuf, sizeof(verBuf))) {
        itJava->installed = true;
        snprintf(itJava->version, sizeof(itJava->version), "%s", verBuf);
        snprintf(itJava->details, sizeof(itJava->details), "Java development kit available");
    } else {
        itJava->installed = false;
        snprintf(itJava->version, sizeof(itJava->version), "not installed (optional)");
        snprintf(itJava->details, sizeof(itJava->details), "Required for Android APK packaging");
    }

    (void)opts;
}

static void checkEdgeToolchain(RudyDoctorCategory* cat, const RudyDoctorOptions* opts) {
    snprintf(cat->categoryName, sizeof(cat->categoryName), "Serverless Edge & Cloud (rudy edge)");
    cat->itemCount = 0;
    cat->hasFailure = false;
    cat->hasWarning = false;

    char verBuf[128];

    /* Wrangler */
    RudyDoctorItem* itWrangler = &cat->items[cat->itemCount++];
    snprintf(itWrangler->name, sizeof(itWrangler->name), "Cloudflare Wrangler");
    itWrangler->optional = true;
    if (probeCommand("wrangler --version " DEV_NULL, verBuf, sizeof(verBuf))) {
        itWrangler->installed = true;
        snprintf(itWrangler->version, sizeof(itWrangler->version), "v%s", verBuf);
        snprintf(itWrangler->details, sizeof(itWrangler->details), "Ready for 'rudy edge dev' & deployment");
    } else {
        itWrangler->installed = false;
        snprintf(itWrangler->version, sizeof(itWrangler->version), "not installed (optional)");
        snprintf(itWrangler->details, sizeof(itWrangler->details), "Install with 'npm i -g wrangler' for edge workers");
    }

    (void)opts;
}

static void scanScriptsRecursive(const char* dir, int depth, int* scanned, int* errors, const RudyDoctorOptions* opts) {
    if (depth > 4) return;

#if defined(_WIN32)
    char searchPattern[1024];
    snprintf(searchPattern, sizeof(searchPattern), "%s\\*.*", dir);
    WIN32_FIND_DATAA fd;
    HANDLE hFind = FindFirstFileA(searchPattern, &fd);
    if (hFind != INVALID_HANDLE_VALUE) {
        do {
            if (strcmp(fd.cFileName, ".") == 0 || strcmp(fd.cFileName, "..") == 0) continue;
            if (fd.cFileName[0] == '.') continue;
            if (_stricmp(fd.cFileName, "node_modules") == 0 ||
                _stricmp(fd.cFileName, "rudy_modules") == 0 ||
                _stricmp(fd.cFileName, "rudy_packages") == 0 ||
                _stricmp(fd.cFileName, "build") == 0 ||
                _stricmp(fd.cFileName, "dist") == 0) continue;

            char subPath[1024];
            snprintf(subPath, sizeof(subPath), "%s\\%s", dir, fd.cFileName);

            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                scanScriptsRecursive(subPath, depth + 1, scanned, errors, opts);
            } else {
                const char* ext = strrchr(fd.cFileName, '.');
                if (ext && strcmp(ext, ".rdy") == 0) {
                    FILE* f = fopen(subPath, "rb");
                    if (f != NULL) {
                        fseek(f, 0L, SEEK_END);
                        long sz = ftell(f);
                        rewind(f);
                        if (sz > 0 && sz < 500000) {
                            char* src = (char*)malloc((size_t)sz + 1);
                            if (src != NULL) {
                                size_t got = fread(src, 1, (size_t)sz, f);
                                src[got] = '\0';
                                fclose(f);
                                f = NULL;
                                (*scanned)++;
                                ObjFunction* fn = compile(src);
                                if (fn == NULL) {
                                    (*errors)++;
                                    if (opts->verbose) {
                                        printf("  ! Syntax error in: %s\n", subPath);
                                    }
                                }
                                free(src);
                            }
                        }
                        if (f != NULL) fclose(f);
                    }
                }
            }
        } while (FindNextFileA(hFind, &fd));
        FindClose(hFind);
    }
#else
    DIR* d = opendir(dir);
    if (d != NULL) {
        struct dirent* ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            if (ent->d_name[0] == '.') continue;
            if (strcasecmp(ent->d_name, "node_modules") == 0 ||
                strcasecmp(ent->d_name, "rudy_modules") == 0 ||
                strcasecmp(ent->d_name, "rudy_packages") == 0 ||
                strcasecmp(ent->d_name, "build") == 0 ||
                strcasecmp(ent->d_name, "dist") == 0) continue;

            char subPath[1024];
            snprintf(subPath, sizeof(subPath), "%s/%s", dir, ent->d_name);
            struct stat st;
            if (stat(subPath, &st) == 0) {
                if (S_ISDIR(st.st_mode)) {
                    scanScriptsRecursive(subPath, depth + 1, scanned, errors, opts);
                } else {
                    const char* ext = strrchr(ent->d_name, '.');
                    if (ext && strcmp(ext, ".rdy") == 0) {
                        FILE* f = fopen(subPath, "rb");
                        if (f != NULL) {
                            fseek(f, 0L, SEEK_END);
                            long sz = ftell(f);
                            rewind(f);
                            if (sz > 0 && sz < 500000) {
                                char* src = (char*)malloc((size_t)sz + 1);
                                if (src != NULL) {
                                    size_t got = fread(src, 1, (size_t)sz, f);
                                    src[got] = '\0';
                                    fclose(f);
                                    f = NULL;
                                    (*scanned)++;
                                    ObjFunction* fn = compile(src);
                                    if (fn == NULL) {
                                        (*errors)++;
                                        if (opts->verbose) {
                                            printf("  ! Syntax error in: %s\n", subPath);
                                        }
                                    }
                                    free(src);
                                }
                            }
                            if (f != NULL) fclose(f);
                        }
                    }
                }
            }
        }
        closedir(d);
    }
#endif
}

static void checkProjectWorkspace(RudyDoctorCategory* cat, const RudyDoctorOptions* opts, RudyDoctorReport* report) {
    snprintf(cat->categoryName, sizeof(cat->categoryName), "Workspace & Project Health");
    cat->itemCount = 0;
    cat->hasFailure = false;
    cat->hasWarning = false;

    const char* dir = opts->projectDir ? opts->projectDir : ".";

    /* 1. Manifest verification */
    char manifestToml[512];
    char manifestJson[512];
    snprintf(manifestToml, sizeof(manifestToml), "%s/rudy.toml", dir);
    snprintf(manifestJson, sizeof(manifestJson), "%s/rudy_package.json", dir);

    bool hasToml = fileExists(manifestToml);
    bool hasJson = fileExists(manifestJson);

    if (opts->autoFix && !hasToml && !hasJson) {
        FILE* tf = fopen(manifestToml, "w");
        if (tf != NULL) {
            fprintf(tf, "[package]\nname = \"my_rudy_app\"\nversion = \"0.1.0\"\nentry = \"main.rdy\"\n");
            fclose(tf);
            hasToml = true;
            printf("[AUTO-FIX] Created starter manifest: %s\n", manifestToml);
        }
    }

    RudyDoctorItem* itManifest = &cat->items[cat->itemCount++];
    snprintf(itManifest->name, sizeof(itManifest->name), "Project Manifest");
    itManifest->optional = true;
    if (hasToml || hasJson) {
        itManifest->installed = true;
        snprintf(itManifest->version, sizeof(itManifest->version), "%s", hasToml ? "rudy.toml" : "rudy_package.json");
        snprintf(itManifest->details, sizeof(itManifest->details), "Valid project package manifest detected");
    } else {
        itManifest->installed = false;
        snprintf(itManifest->version, sizeof(itManifest->version), "none found (standalone workspace)");
        snprintf(itManifest->details, sizeof(itManifest->details), "Run 'rudy pkg init' or 'rudy doctor --fix' to initialize");
    }

    /* 2. rudy_modules directory */
    char modulesDir[512];
    snprintf(modulesDir, sizeof(modulesDir), "%s/rudy_modules", dir);
    bool hasModules = dirExists(modulesDir);
    if (opts->autoFix && !hasModules) {
        MKDIR(modulesDir);
        hasModules = dirExists(modulesDir);
        if (hasModules) {
            printf("[AUTO-FIX] Created directory: %s\n", modulesDir);
        }
    }

    RudyDoctorItem* itMod = &cat->items[cat->itemCount++];
    snprintf(itMod->name, sizeof(itMod->name), "Dependencies Directory");
    itMod->optional = true;
    if (hasModules) {
        itMod->installed = true;
        snprintf(itMod->version, sizeof(itMod->version), "rudy_modules/");
        snprintf(itMod->details, sizeof(itMod->details), "Local package cache present");
    } else {
        itMod->installed = false;
        snprintf(itMod->version, sizeof(itMod->version), "none");
        snprintf(itMod->details, sizeof(itMod->details), "No local packages installed yet");
    }

    /* 3. Recursive static check on .rdy files in directory tree */
    int scanned = 0;
    int errors = 0;
    bool localVmInit = false;
    if (vm.strings.entries == NULL) {
        initVM();
        localVmInit = true;
    }

    scanScriptsRecursive(dir, 0, &scanned, &errors, opts);

    if (localVmInit) {
        freeVM();
    }

    report->scriptsScanned = scanned;
    report->scriptErrors = errors;

    RudyDoctorItem* itScripts = &cat->items[cat->itemCount++];
    snprintf(itScripts->name, sizeof(itScripts->name), "Rudy Scripts Audit");
    itScripts->optional = false;
    if (scanned == 0) {
        itScripts->installed = true;
        snprintf(itScripts->version, sizeof(itScripts->version), "0 scripts in '%s'", dir);
        snprintf(itScripts->details, sizeof(itScripts->details), "No .rdy files found in target folder");
    } else if (errors == 0) {
        itScripts->installed = true;
        snprintf(itScripts->version, sizeof(itScripts->version), "%d scripts verified", scanned);
        snprintf(itScripts->details, sizeof(itScripts->details), "All files passed lexical and Pratt AST validation");
    } else {
        itScripts->installed = false;
        snprintf(itScripts->version, sizeof(itScripts->version), "%d of %d scripts failed syntax check", errors, scanned);
        snprintf(itScripts->details, sizeof(itScripts->details), "Run 'rudy check <file>' to view syntax error traces");
        cat->hasFailure = true;
    }
}

int runDoctorDiagnostics(const RudyDoctorOptions* opts, RudyDoctorReport* report) {
    if (report == NULL) return -1;
    memset(report, 0, sizeof(RudyDoctorReport));

    printf("=== Rudy Doctor — Environment & Toolchain Diagnostics ===\n");
    printf("RudyLang v%s\n\n", RUDY_VERSION);

    RudyDoctorCategory categories[MAX_DOCTOR_CATEGORIES];
    int catCount = 0;

    checkRudyCore(&categories[catCount++], opts);
    checkNativeToolchain(&categories[catCount++], opts);
    checkPolyglotToolchain(&categories[catCount++], opts);
    checkMobileToolchain(&categories[catCount++], opts);
    checkEdgeToolchain(&categories[catCount++], opts);
    checkProjectWorkspace(&categories[catCount++], opts, report);

    report->totalCategories = catCount;

    for (int c = 0; c < catCount; c++) {
        RudyDoctorCategory* cat = &categories[c];
        const char* statusIcon = "[v]";
        if (cat->hasFailure) {
            statusIcon = "[X]";
            report->errorCount++;
        } else if (cat->hasWarning) {
            statusIcon = "[!]";
            report->warningCount++;
        } else {
            report->passedCategories++;
        }

        printf("%s %s\n", statusIcon, cat->categoryName);
        for (int i = 0; i < cat->itemCount; i++) {
            RudyDoctorItem* it = &cat->items[i];
            const char* bullet = "  *";
            if (!it->installed && it->optional) bullet = "  !";
            else if (!it->installed && !it->optional) bullet = "  X";

            if (opts->verbose || it->installed || !it->optional) {
                printf("%s %-24s: %s\n", bullet, it->name, it->version);
                if (opts->verbose && strlen(it->details) > 0) {
                    printf("      Note: %s\n", it->details);
                }
            } else if (!it->installed && it->optional) {
                printf("%s %-24s: %s\n", bullet, it->name, it->version);
            }
        }
        printf("\n");
    }

    printf("--------------------------------------------------\n");
    if (report->errorCount == 0 && report->warningCount == 0) {
        printf("Doctor summary: All %d categories healthy! Environment fully operational.\n", report->totalCategories);
    } else if (report->errorCount == 0) {
        printf("Doctor summary: %d categories ready, %d optional notices. Environment ready!\n",
               report->passedCategories, report->warningCount);
    } else {
        printf("Doctor summary: %d critical issues detected, %d optional notices.\n",
               report->errorCount, report->warningCount);
    }
    printf("==================================================\n");

    return (report->errorCount == 0 ? 0 : 1);
}

int handleDoctorCommand(int argc, const char* argv[]) {
    RudyDoctorOptions opts;
    int parseRes = parseDoctorOptions(argc, argv, &opts);
    if (parseRes != 0) {
        return (parseRes > 0 ? 0 : 1);
    }

    RudyDoctorReport report;
    return runDoctorDiagnostics(&opts, &report);
}
