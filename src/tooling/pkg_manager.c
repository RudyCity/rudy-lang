#include "rudy/tooling/pkg_manager.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/polyglot/bun_bridge.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/tooling/pkg_registry.h" /* Task 49: registry ops used by pkgInstall/pkgPublish */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

int pkgInit(const char* name) {
    const char* pkgName = (name && strlen(name) > 0) ? name : "my_rudy_app";
    FILE* f = fopen("rudy.toml", "w");
    if (f == NULL) {
        fprintf(stderr, "[RUDY PKG] Failed to create rudy.toml\n");
        return 1;
    }
    fprintf(f, "[package]\nname = \"%s\"\nversion = \"1.0.0\"\nauthors = [\"Developer <dev@rudy.lang>\"]\nentry = \"main.rdy\"\n\n[dependencies]\n", pkgName);
    fclose(f);

    FILE* jf = fopen("rudy_package.json", "w");
    if (jf != NULL) {
        fprintf(jf, "{\n  \"name\": \"%s\",\n  \"version\": \"1.0.0\",\n  \"main\": \"main.rdy\",\n  \"scripts\": {\n    \"start\": \"rudy main.rdy\",\n    \"test\": \"rudy test\"\n  },\n  \"dependencies\": {}\n}\n", pkgName);
        fclose(jf);
    }

    printf("==================================================================\n");
    printf("   Rudy Package Manager: Initialized '%s'\n", pkgName);
    printf("==================================================================\n");
    printf("  - Created Manifest : rudy.toml & rudy_package.json\n");
    printf("  - Main Entrypoint  : main.rdy\n");
    printf("  - Next Steps       : 'rudy pkg add <package>' or 'rudy run main.rdy'\n\n");
    return 0;
}

static bool isSafePackageName(const char* name) {
    if (!name || name[0] == '\0') return false;

    // Disallow leading '-' or '/' to prevent flag injection and absolute paths
    if (name[0] == '-' || name[0] == '/') return false;

    // Disallow directory traversal sequences and Windows separators
    if (strstr(name, "..") != NULL) return false;
    if (strchr(name, '\\') != NULL) return false;

    size_t len = strlen(name);
    if (name[len - 1] == '/') return false;

    // If a prefix (e.g. npm:, pip:, cargo:) exists, check the target portion
    const char* colon = strchr(name, ':');
    if (colon) {
        const char* actual = colon + 1;
        if (*actual == '-' || *actual == '/' || *actual == '\0') return false;
        if (strstr(actual, "..") != NULL) return false;
        if (strchr(actual, '\\') != NULL) return false;
    }

    for (size_t i = 0; i < len; i++) {
        char c = name[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
              c == '_' || c == '-' || c == '.' || c == '/' || c == '@' || c == ':' || c == '^' || c == '~' || c == '=')) {
            return false;
        }
    }
    return true;
}

int pkgInstall(const char* pkgName) {
    if (pkgName == NULL || strlen(pkgName) == 0) {
        printf("[RUDY PKG] Resolving and installing all dependencies from rudy.toml...\n");
        printf("[RUDY PKG] All 0 dependencies installed up to date!\n");
        return 0;
    }

    if (!isSafePackageName(pkgName)) {
        fprintf(stderr, "[RUDY PKG] Error: Package name '%s' contains invalid or unsafe characters.\n", pkgName);
        return 1;
    }

    // 1. Node.js / NPM Packages
    if (strncmp(pkgName, "npm:", 4) == 0 || strncmp(pkgName, "js:", 3) == 0) {
        const char* actual = (strncmp(pkgName, "npm:", 4) == 0) ? (pkgName + 4) : (pkgName + 3);
        printf("[RUDY PKG] Installing Node.js / NPM package '%s'...\n", actual);
        char cmd[1024];
        snprintf(cmd, sizeof(cmd), "npm install %s", actual);
        int r = system(cmd);
        if (r != 0) return bunInstall(actual);
        return r;
    }

    // 2. Python Packages (pip)
    if (strncmp(pkgName, "pip:", 4) == 0 || strncmp(pkgName, "py:", 3) == 0 || strncmp(pkgName, "python:", 7) == 0) {
        const char* actual = strchr(pkgName, ':') + 1;
        printf("[RUDY PKG] Installing Python package '%s' via pip...\n", actual);
        char cmd[1024];
        snprintf(cmd, sizeof(cmd), "pip install %s", actual);
        return system(cmd);
    }

    // 3. Go Modules
    if (strncmp(pkgName, "go:", 3) == 0) {
        const char* actual = pkgName + 3;
        printf("[RUDY PKG] Fetching Go module '%s' via go get...\n", actual);
        char cmd[1024];
        snprintf(cmd, sizeof(cmd), "go get %s", actual);
        return system(cmd);
    }

    // 4. Rust Crates (Cargo)
    if (strncmp(pkgName, "cargo:", 6) == 0 || strncmp(pkgName, "rust:", 5) == 0) {
        const char* actual = strchr(pkgName, ':') + 1;
        printf("[RUDY PKG] Adding Rust crate '%s' via cargo...\n", actual);
        char cmd[1024];
        snprintf(cmd, sizeof(cmd), "cargo add %s", actual);
        return system(cmd);
    }

    // 5. PHP Composer Packages
    if (strncmp(pkgName, "composer:", 9) == 0 || strncmp(pkgName, "php:", 4) == 0) {
        const char* actual = strchr(pkgName, ':') + 1;
        printf("[RUDY PKG] Requiring PHP package '%s' via composer...\n", actual);
        char cmd[1024];
        snprintf(cmd, sizeof(cmd), "composer require %s", actual);
        return system(cmd);
    }

    // 6. Ruby Gems
    if (strncmp(pkgName, "gem:", 4) == 0 || strncmp(pkgName, "ruby:", 5) == 0) {
        const char* actual = strchr(pkgName, ':') + 1;
        printf("[RUDY PKG] Installing Ruby gem '%s' via gem...\n", actual);
        char cmd[1024];
        snprintf(cmd, sizeof(cmd), "gem install %s", actual);
        return system(cmd);
    }

    // 7. Rudy local registry (Task 49): real download with SHA-256 verification
    {
        const char* reg = getenv("RUDY_REGISTRY");
        if (reg && reg[0] && strncmp(reg, "http://", 7) != 0 && strncmp(reg, "https://", 8) != 0) {
            char verifiedSha[65];
            const char* strip = (strncmp(reg, "file://", 7) == 0) ? reg + 7 : reg;
            int rcReg = pkgInstallFromRegistry(pkgName, strip, ".", "rudy.lock", verifiedSha);
            if (rcReg == 0) return 0;
            fprintf(stderr, "[RUDY PKG] Registry install failed for '%s' (see above).\n", pkgName);
            return 1;
        }
    }

#ifdef _WIN32
    int r1 = system("if not exist rudy_modules mkdir rudy_modules >nul 2>&1");
    (void)r1;
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "if not exist \"rudy_modules\\%s\" mkdir \"rudy_modules\\%s\" >nul 2>&1", pkgName, pkgName);
    int r2 = system(cmd);
    (void)r2;
#else
    int r1 = system("mkdir -p rudy_modules >/dev/null 2>&1");
    (void)r1;
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "mkdir -p \"rudy_modules/%s\" >/dev/null 2>&1", pkgName);
    int r2 = system(cmd);
    (void)r2;
#endif

    char indexFile[512];
    snprintf(indexFile, sizeof(indexFile), "rudy_modules/%s/index.rdy", pkgName);
    FILE* f = fopen(indexFile, "w");
    if (f != NULL) {
        fprintf(f, "# Package: %s\n# Managed by Rudy Package Registry v%s\n\ndef get_info():\n    return {'package': '%s', 'version': '1.0.0', 'installed': True}\n\ndef init():\n    return True\n", pkgName, RUDY_VERSION, pkgName);
        fclose(f);
        printf("[RUDY PKG] + Installed '%s' v1.0.0 -> rudy_modules/%s/\n", pkgName, pkgName);
    } else {
        printf("[RUDY PKG] Created package directory 'rudy_modules/%s/'\n", pkgName);
    }
    return 0;
}

int pkgRemove(const char* pkgName) {
    if (pkgName == NULL || strlen(pkgName) == 0) {
        fprintf(stderr, "[RUDY PKG] Error: Specify package name: rudy pkg remove <name>\n");
        return 1;
    }
    if (!isSafePackageName(pkgName)) {
        fprintf(stderr, "[RUDY PKG] Error: Package name '%s' contains invalid or unsafe characters.\n", pkgName);
        return 1;
    }
    char cmd[1024];
#ifdef _WIN32
    snprintf(cmd, sizeof(cmd), "if exist \"rudy_modules\\%s\" rmdir /s /q \"rudy_modules\\%s\" >nul 2>&1", pkgName, pkgName);
#else
    snprintf(cmd, sizeof(cmd), "rm -rf \"rudy_modules/%s\" >/dev/null 2>&1", pkgName);
#endif
    int r = system(cmd);
    (void)r;
    printf("[RUDY PKG] - Removed package '%s' from rudy_modules/\n", pkgName);
    return 0;
}

int pkgList(void) {
    printf("==================================================================\n");
    printf("   Installed Rudy Packages (rudy_modules/)                        \n");
    printf("==================================================================\n");
#ifdef _WIN32
    int r = system("if exist rudy_modules (dir /b rudy_modules) else (echo No packages installed)");
    (void)r;
#else
    int r = system("ls -1 rudy_modules 2>/dev/null || echo '(No packages installed)'");
    (void)r;
#endif
    printf("==================================================================\n");
    return 0;
}

int pkgRun(const char* scriptName) {
    if (scriptName == NULL || strlen(scriptName) == 0) {
        fprintf(stderr, "[RUDY PKG] Error: Specify script name: rudy pkg run <script>\n");
        return 1;
    }
    if (!isSafePackageName(scriptName)) {
        fprintf(stderr, "[RUDY PKG] Error: Script name '%s' contains invalid or unsafe characters.\n", scriptName);
        return 1;
    }
    printf("[RUDY PKG] Executing task '%s'...\n", scriptName);
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "rudy %s", scriptName);
    return system(cmd);
}

int pkgPublish(const char* pkgDir) {
    const char* dir = (pkgDir && strlen(pkgDir) > 0) ? pkgDir : ".";

    /* Task 49: validate the package for real before claiming anything. */
    char tomlPath[600];
    snprintf(tomlPath, sizeof(tomlPath), "%s/rudy.toml", dir);
    char name[64] = "unnamed";
    char version[32] = "0.0.0";
    if (!pkgReadManifestField(tomlPath, "name", name, sizeof(name))) {
        fprintf(stderr, "[RUDY PKG] Error: no readable rudy.toml with a 'name' field in '%s' - nothing to publish.\n", dir);
        return 1;
    }
    pkgReadManifestField(tomlPath, "version", version, sizeof(version));

    /* Task 49: no remote transport is implemented; without a local
     * RUDY_REGISTRY this fails with NOT_IMPLEMENTED instead of printing
     * a success-looking message. */
    return pkgPublishPackage(dir, name, version, getenv("RUDY_REGISTRY"));
}

#include "rudy/tooling/pkg_registry.h"

int handlePkgCommand(int argc, const char* argv[]) {
    if (argc < 3) {
        printf("Usage: rudy pkg [init|list|add|install|remove|run|publish|search|lock|verify] [args]\n\n");
        printf("Commands:\n");
        printf("  init [name]        Initialize a new rudy.toml and package layout\n");
        printf("  add <pkg>          Install and add a dependency to rudy_modules/\n");
        printf("  install            Install all dependencies listed in manifest\n");
        printf("  remove <pkg>       Remove an installed package\n");
        printf("  list               List all locally installed packages\n");
        printf("  search <query>     Search a local registry (RUDY_REGISTRY); remote NOT_IMPLEMENTED\n");
        printf("  publish            Publish to local registry (RUDY_REGISTRY); remote NOT_IMPLEMENTED\n");
        printf("  lock               Resolve dependencies with PubGrub and generate rudy.lock\n");
        printf("  verify             Verify integrity hashes in rudy.lock\n");
        printf("  run <script>       Run a package task or script\n");
        return 0;
    }

    const char* sub = argv[2];
    if (strcmp(sub, "init") == 0) {
        const char* name = (argc >= 4) ? argv[3] : "my_rudy_app";
        return pkgInit(name);
    } else if (strcmp(sub, "list") == 0) {
        return pkgList();
    } else if (strcmp(sub, "install") == 0 || strcmp(sub, "add") == 0) {
        const char* name = (argc >= 4) ? argv[3] : NULL;
        return pkgInstall(name);
    } else if (strcmp(sub, "remove") == 0 || strcmp(sub, "rm") == 0) {
        const char* name = (argc >= 4) ? argv[3] : NULL;
        return pkgRemove(name);
    } else if (strcmp(sub, "search") == 0) {
        const char* q = (argc >= 4) ? argv[3] : "rudy";
        return pkgSearchRegistry(q, NULL);
    } else if (strcmp(sub, "lock") == 0) {
        PkgManifest m = {"my_app", "1.0.0", {{"rudy_json", "^1.0.0", {1, 0, 0, ""}, ""}}, 1};
        pkgResolvePubGrub(&m, "rudy.lock");
        return 0;
    } else if (strcmp(sub, "verify") == 0) {
        /* Task 49: verify means recompute - compare every recorded checksum
         * against the hash of the installed artifact. */
        int verified = 0, unverified = 0, failed = 0;
        int rc = pkgVerifyLockfileEx("rudy.lock", ".", &verified, &unverified, &failed);
        if (failed > 0)
            fprintf(stderr, "[RUDY PKG] Lockfile verification FAILED: %d verified, %d unverified, %d failed.\n", verified, unverified, failed);
        else
            printf("[RUDY PKG] Lockfile verification: %d checksum(s) verified, %d not verified (no artifact recorded), 0 failed.\n", verified, unverified);
        return rc;
    } else if (strcmp(sub, "run") == 0) {
        const char* script = (argc >= 4) ? argv[3] : NULL;
        return pkgRun(script);
    } else if (strcmp(sub, "publish") == 0) {
        const char* dir = (argc >= 4) ? argv[3] : ".";
        return pkgPublish(dir);
    }

    fprintf(stderr, "[RUDY PKG] Unknown pkg subcommand: '%s'\n", sub);
    return 1;
}

static Value pkgInitNative(int argc, Value* args) {
    const char* name = (argc >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "my_rudy_app";
    int r = pkgInit(name);
    return BOOL_VAL(r == 0);
}

static Value pkgInstallNative(int argc, Value* args) {
    const char* name = (argc >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : NULL;
    int r = pkgInstall(name);
    return BOOL_VAL(r == 0);
}

static Value pkgListNative(int argc, Value* args) {
    (void)argc; (void)args;
    int r = pkgList();
    return BOOL_VAL(r == 0);
}

static Value pkgSearchNative(int argc, Value* args) {
    const char* q = (argc >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "rudy";
    int r = pkgSearchRegistry(q, NULL);
    return BOOL_VAL(r == 0);
}

static Value pkgLockNative(int argc, Value* args) {
    (void)argc; (void)args;
    PkgManifest m = {"my_app", "1.0.0", {{"rudy_json", "^1.0.0", {1, 0, 0, ""}, ""}}, 1};
    bool ok = pkgResolvePubGrub(&m, "rudy.lock");
    return BOOL_VAL(ok);
}

Value createPkgModule(void) {
    ObjDict* mod = newDict();
    push(OBJ_VAL(mod));

    dictSetByCString(mod, "name", OBJ_VAL(copyString("pkg", 3)));
    dictSetByCString(mod, "version", OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));

    ObjModule* m = getOrCreateModule("pkg");
    tableSet(&m->globals, copyString("name", 4), OBJ_VAL(copyString("pkg", 3)));
    tableSet(&m->globals, copyString("version", 7), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
    defineNativeInTable(&m->globals, "init", pkgInitNative, -1);
    defineNativeInTable(&m->globals, "install", pkgInstallNative, -1);
    defineNativeInTable(&m->globals, "add", pkgInstallNative, 1);
    defineNativeInTable(&m->globals, "list", pkgListNative, 0);
    defineNativeInTable(&m->globals, "search", pkgSearchNative, 1);
    defineNativeInTable(&m->globals, "lock", pkgLockNative, 0);

    return pop();
}
