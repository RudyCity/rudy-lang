#include "rudy/runtime/vm_internal.h"
#include "rudy/frontend/compiler.h"
#include "rudy/polyglot/python_bridge.h"
#include "rudy/core/path_util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#if !defined(_WIN32) && !defined(_WIN64)
#include <dirent.h>
#include <sys/stat.h>
#endif

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

static char vmScriptDirBuf[1024] = {0};

void setVmScriptDir(const char* dir) {
    if (dir != NULL) {
        strncpy(vmScriptDirBuf, dir, sizeof(vmScriptDirBuf) - 1);
        vmScriptDirBuf[sizeof(vmScriptDirBuf) - 1] = '\0';
    } else {
        vmScriptDirBuf[0] = '\0';
    }
}

const char* getVmScriptDir(void) {
    return vmScriptDirBuf;
}

static char* readModuleFile(const char* path) {
    FILE* file = fopen(path, "rb");
    if (file == NULL) return NULL;

    fseek(file, 0L, SEEK_END);
    size_t fileSize = (size_t)ftell(file);
    rewind(file);

    char* buffer = (char*)malloc(fileSize + 1);
    if (buffer == NULL) {
        fclose(file);
        return NULL;
    }

    size_t bytesRead = fread(buffer, sizeof(char), fileSize, file);
    buffer[bytesRead] = '\0';
    fclose(file);

    if (bytesRead >= 3 && (unsigned char)buffer[0] == 0xEF &&
        (unsigned char)buffer[1] == 0xBB && (unsigned char)buffer[2] == 0xBF) {
        memmove(buffer, buffer + 3, bytesRead - 3 + 1);
    }

    return buffer;
}

// Search immediate subdirectories of `dir` for the module file.
// Used as a fallback so flat `import modname` keeps working when modules
// are organized into per-package subfolders.
static bool findModuleInSubdirs(const char* dir, const char* relPath,
                                char* outPath, size_t outPathSize) {
#ifdef _WIN32
    char pattern[1024];
    snprintf(pattern, sizeof(pattern), "%s/*", dir);
    WIN32_FIND_DATAA fd;
    HANDLE hFind = FindFirstFileA(pattern, &fd);
    if (hFind == INVALID_HANDLE_VALUE) return false;
    bool found = false;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        const char* sub = fd.cFileName;
        if (strcmp(sub, ".") == 0 || strcmp(sub, "..") == 0) continue;
        snprintf(outPath, outPathSize, "%s/%s/%s.rdy", dir, sub, relPath);
        if (fileExists(outPath)) { found = true; break; }
        snprintf(outPath, outPathSize, "%s/%s/%s/__init__.rdy", dir, sub, relPath);
        if (fileExists(outPath)) { found = true; break; }
    } while (FindNextFileA(hFind, &fd));
    FindClose(hFind);
    return found;
#else
    DIR* d = opendir(dir);
    if (d == NULL) return false;
    struct dirent* entry;
    char subPath[1024];
    bool found = false;
    while ((entry = readdir(d)) != NULL) {
        const char* sub = entry->d_name;
        if (strcmp(sub, ".") == 0 || strcmp(sub, "..") == 0) continue;
        snprintf(subPath, sizeof(subPath), "%s/%s", dir, sub);
        struct stat st;
        if (stat(subPath, &st) != 0 || !S_ISDIR(st.st_mode)) continue;
        snprintf(outPath, outPathSize, "%s/%s.rdy", subPath, relPath);
        if (fileExists(outPath)) { found = true; break; }
        snprintf(outPath, outPathSize, "%s/__init__.rdy", subPath);
        if (fileExists(outPath)) { found = true; break; }
    }
    closedir(d);
    return found;
#endif
}

static bool s_isolatedImports = false;

void vmSetIsolatedImports(bool isolated) { s_isolatedImports = isolated; }
bool vmIsolatedImports(void) { return s_isolatedImports; }

static bool findModuleFile(const char* modName, char* outPath, size_t outPathSize) {
    char relPath[512];
    size_t len = strlen(modName);
    if (len >= sizeof(relPath)) len = sizeof(relPath) - 1;
    for (size_t i = 0; i < len; i++) {
        relPath[i] = (modName[i] == '.') ? '/' : modName[i];
    }
    relPath[len] = '\0';

    const char* lastSlash = strrchr(relPath, '/');
    const char* baseName = (lastSlash != NULL) ? lastSlash + 1 : relPath;

    const char* dirs[64];
    int dirCount = 0;

    /* B-7: under -I the working directory and the script's own directory are
     * not import roots, so a checkout cannot inject a module into an isolated
     * run. Explicit sys.path entries still apply. */
    if (!s_isolatedImports) {
        const char* scriptDir = getVmScriptDir();
        if (scriptDir[0] != '\0' && strcmp(scriptDir, ".") != 0) {
            dirs[dirCount++] = scriptDir;
        }
        dirs[dirCount++] = ".";
    }

    Value sysModVal;
    if (tableGet(&vm.modules, copyString("sys", 3), &sysModVal) && IS_MODULE(sysModVal)) {
        ObjModule* sysMod = AS_MODULE(sysModVal);
        Value pathVal;
        if (tableGet(&sysMod->globals, copyString("path", 4), &pathVal) && IS_LIST(pathVal)) {
            ObjList* pathList = AS_LIST(pathVal);
            for (int i = 0; i < pathList->items.count && dirCount < 36; i++) {
                if (IS_STRING(pathList->items.values[i])) {
                    const char* p = AS_CSTRING(pathList->items.values[i]);
                    if (p[0] != '\0') dirs[dirCount++] = p;
                }
            }
        }
    }

    const char* envPath = getenv("RUDY_PATH");
    char envCopy[1024];
    if (envPath != NULL && strlen(envPath) > 0) {
        strncpy(envCopy, envPath, sizeof(envCopy) - 1);
        envCopy[sizeof(envCopy) - 1] = '\0';
        char* tok = strtok(envCopy, ";:");
        while (tok != NULL && dirCount < 45) {
            dirs[dirCount++] = tok;
            tok = strtok(NULL, ";:");
        }
    }

    dirs[dirCount++] = "./rudy_packages";
    dirs[dirCount++] = "./stdlib";
    dirs[dirCount++] = "./modules";

    // Global / Binary installation directory modules lookup
#ifdef _WIN32
    static char exeModulesDir[512] = {0};
    static char exeRudyModulesDir[512] = {0};
    static char exeStdlibDir[512] = {0};
    static bool exeDirsInited = false;
    if (!exeDirsInited) {
        char exePath[512];
        DWORD exeLen = GetModuleFileNameA(NULL, exePath, (DWORD)sizeof(exePath));
        if (exeLen > 0 && exeLen < sizeof(exePath)) {
            char* exeLastSlash = strrchr(exePath, '\\');
            if (exeLastSlash != NULL) *exeLastSlash = '\0';
            snprintf(exeModulesDir, sizeof(exeModulesDir), "%s/modules", exePath);
            snprintf(exeRudyModulesDir, sizeof(exeRudyModulesDir), "%s/rudy_modules", exePath);
            snprintf(exeStdlibDir, sizeof(exeStdlibDir), "%s/stdlib", exePath);
        }
        exeDirsInited = true;
    }
    if (exeModulesDir[0] != '\0' && dirCount < 60) dirs[dirCount++] = exeModulesDir;
    if (exeRudyModulesDir[0] != '\0' && dirCount < 60) dirs[dirCount++] = exeRudyModulesDir;
    if (exeStdlibDir[0] != '\0' && dirCount < 60) dirs[dirCount++] = exeStdlibDir;
#else
    static char exeModulesDir[512] = {0};
    static char exeRudyModulesDir[512] = {0};
    static char exeStdlibDir[512] = {0};
    static bool exeDirsInited = false;
    if (!exeDirsInited) {
        char exePath[512];
        ssize_t elen = readlink("/proc/self/exe", exePath, sizeof(exePath) - 1);
        if (elen > 0) {
            exePath[elen] = '\0';
            char* lastSlash = strrchr(exePath, '/');
            if (lastSlash != NULL) *lastSlash = '\0';
            snprintf(exeModulesDir, sizeof(exeModulesDir), "%s/modules", exePath);
            snprintf(exeRudyModulesDir, sizeof(exeRudyModulesDir), "%s/rudy_modules", exePath);
            snprintf(exeStdlibDir, sizeof(exeStdlibDir), "%s/stdlib", exePath);
        }
        exeDirsInited = true;
    }
    if (exeModulesDir[0] != '\0' && dirCount < 60) dirs[dirCount++] = exeModulesDir;
    if (exeRudyModulesDir[0] != '\0' && dirCount < 60) dirs[dirCount++] = exeRudyModulesDir;
    if (exeStdlibDir[0] != '\0' && dirCount < 60) dirs[dirCount++] = exeStdlibDir;
#endif

    for (int i = 0; i < dirCount; i++) {
        const char* d = dirs[i];

        snprintf(outPath, outPathSize, "%s/%s.rdy", d, relPath);
        if (fileExists(outPath)) return true;

        snprintf(outPath, outPathSize, "%s/%s/__init__.rdy", d, relPath);
        if (fileExists(outPath)) return true;

        snprintf(outPath, outPathSize, "%s/%s/%s.rdy", d, relPath, baseName);
        if (fileExists(outPath)) return true;

        snprintf(outPath, outPathSize, "%s/%s.py", d, relPath);
        if (fileExists(outPath)) return true;
    }

    // Fallback: search immediate subdirectories of the script dir and "."
    // so flat imports keep working when modules live in per-package folders.
    {
        const char* vmScriptDir = getVmScriptDir();
        if (vmScriptDir[0] != '\0' && strcmp(vmScriptDir, ".") != 0) {
            if (findModuleInSubdirs(vmScriptDir, relPath, outPath, outPathSize)) return true;
        }
        if (findModuleInSubdirs(".", relPath, outPath, outPathSize)) return true;
    }

    return false;
}

ObjModule* vmGetOrLoadModule(ObjString* name) {
    Value modVal;
    ObjModule* existingMod = NULL;
    if (tableGet(&vm.modules, name, &modVal) && IS_MODULE(modVal)) {
        existingMod = AS_MODULE(modVal);
        /* B-7: a module that owns native built-ins is complete. Never execute a
         * working-directory file into it: that is how a local "os.rdy" used to
         * run inside the built-in "os" namespace. */
        Value builtinMark;
        if (tableGet(&existingMod->globals, copyString("__builtin_module__", 18), &builtinMark) &&
            IS_BOOL(builtinMark) && AS_BOOL(builtinMark)) {
            return existingMod;
        }
        Value companionLoaded;
        if (tableGet(&existingMod->globals, copyString("__companion_loaded__", 20), &companionLoaded)) {
            return existingMod;
        }
    }

    char resolvedPath[1024];
    if (findModuleFile(objStringChars(name), resolvedPath, sizeof(resolvedPath))) {
        size_t rLen = strlen(resolvedPath);
        bool isPython = (rLen >= 3 && strcmp(resolvedPath + rLen - 3, ".py") == 0);

        if (!isPython) {
            char* source = readModuleFile(resolvedPath);
            if (source == NULL) {
                if (existingMod != NULL) return existingMod;
                runtimeError("Could not read module file '%s'.", resolvedPath);
                return NULL;
            }

            ObjModule* module = (existingMod != NULL) ? existingMod : newModule(name);
            push(OBJ_VAL(module));
            if (existingMod == NULL) {
                tableSet(&vm.modules, name, OBJ_VAL(module));
            }
            tableSet(&module->globals, copyString("__companion_loaded__", 20), BOOL_VAL(true));
            tableSet(&module->globals, copyString("__name__", 8), OBJ_VAL(name));
            {   /* KI-27 (T31): key-first rooting - the value's
                 * construction allocates after the key is interned. */
                ObjString* fileKey = copyString("__file__", 8);
                push(OBJ_VAL(fileKey));
                tableSet(&module->globals, fileKey, OBJ_VAL(copyString(resolvedPath, (int)strlen(resolvedPath))));
                pop();
            }

            ObjFunction* function = compile(source);
            free(source);
            if (function == NULL) {
                pop();
                if (existingMod == NULL) tableDelete(&vm.modules, name);
                runtimeError("Syntax error in module '%s'.", objStringChars(name));
                return NULL;
            }
            push(OBJ_VAL(function));

            ObjClosure* closure = newClosure(function);
            closure->module = module;
            pop();
            push(OBJ_VAL(closure));

            if (!vmCall(closure, 0)) {
                pop();
                pop();
                if (existingMod == NULL) tableDelete(&vm.modules, name);
                return NULL;
            }

            InterpretResult res = run();
            pop();
            pop();
            if (res != INTERPRET_OK) {
                if (existingMod == NULL) tableDelete(&vm.modules, name);
                return NULL;
            }
            return module;
        }
    }

    if (existingMod != NULL) {
        return existingMod;
    }

    Value pyArgs[1] = { OBJ_VAL(name) };
    Value pyMod = pythonImportModuleNative(1, pyArgs);
    if (IS_DICT(pyMod)) {
        ObjDict* dict = AS_DICT(pyMod);
        Value instVal;
        if (!dictGetByCString(dict, "installed", &instVal) || AS_BOOL(instVal)) {
            ObjModule* module = newModule(name);
            push(OBJ_VAL(module));
            tableSet(&vm.modules, name, OBJ_VAL(module));
            tableSet(&module->globals, copyString("__name__", 8), OBJ_VAL(name));
            tableSet(&module->globals, copyString("__py__", 6), pyMod);
            for (int i = 0; i < dict->capacity; i++) {
                if (dict->entries[i].isOccupied && IS_STRING(dict->entries[i].key)) {
                    tableSet(&module->globals, AS_STRING(dict->entries[i].key), dict->entries[i].value);
                }
            }
            pop();
            return module;
        }
    }

    runtimeError("No module named '%s'.", objStringChars(name));
    return NULL;
}

ObjModule* vmResolveLazyModule(ObjLazyModule* deferred) {
    if (deferred->loaded) return deferred->loaded;
    if (deferred->loading) {
        runtimeError("ImportError: circular lazy module evaluation");
        return NULL;
    }
    deferred->loading = true;
    ObjModule* resolved = vmGetOrLoadModule(deferred->name);
    deferred->loading = false;
    if (resolved == NULL) return NULL;
    deferred->loaded = resolved;
    gcWriteBarrier((Obj*)deferred, OBJ_VAL(resolved));
    return resolved;
}

bool vmExecuteLazyImport(ObjString* name, ObjString* alias) {
    /* Import is intentionally deferred: bind a proxy without loading.
       Loaded on first attribute read, while the proxy stays GC-rooted
       through its binding and VM stack. */
    Table* globals = (vm.frameCount > 0 && vm.frames[vm.frameCount - 1].globals != NULL)
                   ? vm.frames[vm.frameCount - 1].globals : &vm.globals;
    ObjLazyModule* deferred = newLazyModule(name);
    push(OBJ_VAL(deferred));
    ObjString* binding = alias != NULL ? alias : name;
    tableSet(globals, binding, OBJ_VAL(deferred));
    vm.globalsVersion++;
    pop();
    return true;
}

bool vmExecuteImport(ObjString* name, ObjString* alias) {
    ObjModule* module = vmGetOrLoadModule(name);
    if (module == NULL) return false;

    Table* curGlobals = (vm.frameCount > 0 && vm.frames[vm.frameCount - 1].globals != NULL)
                        ? vm.frames[vm.frameCount - 1].globals
                        : &vm.globals;

    // The compiler sets alias == name when no `as` clause is present,
    // so detect an explicit alias by string inequality.
    bool hasExplicitAlias = (alias != NULL && strcmp(objStringChars(alias), objStringChars(name)) != 0);
    ObjString* targetName = hasExplicitAlias ? alias : name;

    const char* dot = strchr(objStringChars(name), '.');
    if (dot != NULL && !hasExplicitAlias) {
        int prefixLen = (int)(dot - objStringChars(name));
        ObjString* topName = copyString(objStringChars(name), prefixLen);
        /* KI-27 (T31): root the fresh name across newModule()'s
         * allocation - otherwise the synthetic parent's name and both
         * tableSet targets dangle after a mid-construction GC. */
        push(OBJ_VAL(topName));
        Value topModVal;
        ObjModule* topMod;
        if (tableGet(&vm.modules, topName, &topModVal) && IS_MODULE(topModVal)) {
            topMod = AS_MODULE(topModVal);
        } else {
            // No parent package module loaded (plain pkg/mod.rdy file):
            // create a synthetic parent to hold the submodule attribute.
            topMod = newModule(topName);
            tableSet(&vm.modules, topName, OBJ_VAL(topMod));
        }
        tableSet(curGlobals, topName, OBJ_VAL(topMod));
        pop(); /* topName */
        // Bind the last dotted component as attribute on the parent.
        const char* lastDot = strrchr(objStringChars(name), '.');
        ObjString* subName = copyString(lastDot + 1, (int)strlen(lastDot + 1));
        tableSet(&topMod->globals, subName, OBJ_VAL(module));
    } else {
        tableSet(curGlobals, targetName, OBJ_VAL(module));
    }
    vm.globalsVersion++;
    return true;
}

bool vmExecuteImportFrom(ObjString* moduleName, ObjString* symName, ObjString* aliasName) {
    ObjModule* module = vmGetOrLoadModule(moduleName);
    if (module == NULL) return false;

    Table* curGlobals = (vm.frameCount > 0 && vm.frames[vm.frameCount - 1].globals != NULL)
                        ? vm.frames[vm.frameCount - 1].globals
                        : &vm.globals;

    if (symName->length == 1 && objStringChars(symName)[0] == '*') {
        for (int i = 0; i < module->globals.capacity; i++) {
            Entry* entry = &module->globals.entries[i];
            if (entry->key != NULL && entry->key->length > 0 && objStringChars(entry->key)[0] != '_') {
                tableSet(curGlobals, entry->key, entry->value);
            }
        }
        vm.globalsVersion++;
        return true;
    }

    Value val;
    if (!tableGet(&module->globals, symName, &val)) {
        val = pyModuleResolveAttr(module, symName);
        if (IS_NONE(val)) {
            char subModBuf[256];
            snprintf(subModBuf, sizeof(subModBuf), "%s.%s", objStringChars(moduleName), objStringChars(symName));
            ObjString* subModName = copyString(subModBuf, (int)strlen(subModBuf));
            ObjModule* subMod = vmGetOrLoadModule(subModName);
            if (subMod != NULL) {
                val = OBJ_VAL(subMod);
            } else {
                runtimeError("Cannot import name '%s' from '%s'.", objStringChars(symName), objStringChars(moduleName));
                return false;
            }
        }
    }

    ObjString* targetName = (aliasName != NULL) ? aliasName : symName;
    tableSet(curGlobals, targetName, val);
    vm.globalsVersion++;
    return true;
}

void vmExecutePrint(uint8_t count) {
    for (int i = count; i > 0; i--) {
        printValue(vm.stackTop[-i]);
        if (vm.exceptionRaised || vm.frameCount == 0) return;
        if (i > 1) printf(" ");
    }
    printf("\n");
    vm.stackTop -= count;
}
