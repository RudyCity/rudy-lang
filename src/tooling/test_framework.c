#include "rudy/tooling/test_framework.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/frontend/compiler.h"
#include "rudy/tooling/repl.h"
#include "rudy/core/diagnostic.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

// ============================================================================
// RudyLang Built-in Testing Framework & CLI Test Engine (RFC-grade unittest)
// ============================================================================

// ----------------------------------------------------------------------------
// 1. TestCase Assertions
// ----------------------------------------------------------------------------

static Value testCaseNoopNative(int argc, Value* args) {
    (void)argc; (void)args;
    return NONE_VAL;
}

static Value testCaseAssertEqualNative(int argc, Value* args) {
    if (argc < 3) {
        runtimeError("assertEqual() requires 2 comparison arguments.");
        return NONE_VAL;
    }
    Value a = args[1];
    Value b = args[2];
    if (!valuesEqual(a, b)) {
        char* strA = valueToStringAlloc(a);
        char* strB = valueToStringAlloc(b);
        const char* msg = (argc >= 4 && IS_STRING(args[3])) ? AS_CSTRING(args[3]) : NULL;
        if (msg) {
            runtimeError("AssertionError: %s (%s != %s)", msg, strA, strB);
        } else {
            runtimeError("AssertionError: %s != %s", strA, strB);
        }
        free(strA);
        free(strB);
    }
    return NONE_VAL;
}

static Value testCaseAssertNotEqualNative(int argc, Value* args) {
    if (argc < 3) {
        runtimeError("assertNotEqual() requires 2 comparison arguments.");
        return NONE_VAL;
    }
    Value a = args[1];
    Value b = args[2];
    if (valuesEqual(a, b)) {
        char* strA = valueToStringAlloc(a);
        const char* msg = (argc >= 4 && IS_STRING(args[3])) ? AS_CSTRING(args[3]) : NULL;
        if (msg) {
            runtimeError("AssertionError: %s (%s == %s)", msg, strA, strA);
        } else {
            runtimeError("AssertionError: values unexpectedly equal (%s == %s)", strA, strA);
        }
        free(strA);
    }
    return NONE_VAL;
}

static Value testCaseAssertTrueNative(int argc, Value* args) {
    if (argc < 2) {
        runtimeError("assertTrue() requires an expression argument.");
        return NONE_VAL;
    }
    if (!isTruthy(args[1])) {
        char* strVal = valueToStringAlloc(args[1]);
        const char* msg = (argc >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : NULL;
        if (msg) {
            runtimeError("AssertionError: %s (expected True, got %s)", msg, strVal);
        } else {
            runtimeError("AssertionError: expected True, got %s", strVal);
        }
        free(strVal);
    }
    return NONE_VAL;
}

static Value testCaseAssertFalseNative(int argc, Value* args) {
    if (argc < 2) {
        runtimeError("assertFalse() requires an expression argument.");
        return NONE_VAL;
    }
    if (isTruthy(args[1])) {
        char* strVal = valueToStringAlloc(args[1]);
        const char* msg = (argc >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : NULL;
        if (msg) {
            runtimeError("AssertionError: %s (expected False, got %s)", msg, strVal);
        } else {
            runtimeError("AssertionError: expected False, got %s", strVal);
        }
        free(strVal);
    }
    return NONE_VAL;
}

static Value testCaseAssertIsNoneNative(int argc, Value* args) {
    if (argc < 2) {
        runtimeError("assertIsNone() requires an argument.");
        return NONE_VAL;
    }
    if (!IS_NONE(args[1])) {
        char* strVal = valueToStringAlloc(args[1]);
        runtimeError("AssertionError: expected None, got %s", strVal);
        free(strVal);
    }
    return NONE_VAL;
}

static Value testCaseAssertIsNotNoneNative(int argc, Value* args) {
    if (argc < 2) {
        runtimeError("assertIsNotNone() requires an argument.");
        return NONE_VAL;
    }
    if (IS_NONE(args[1])) {
        runtimeError("AssertionError: unexpectedly None");
    }
    return NONE_VAL;
}

static Value testCaseAssertInNative(int argc, Value* args) {
    if (argc < 3) {
        runtimeError("assertIn() requires item and container arguments.");
        return NONE_VAL;
    }
    Value item = args[1];
    Value container = args[2];
    bool found = false;

    if (IS_LIST(container)) {
        ObjList* l = AS_LIST(container);
        for (int i = 0; i < l->items.count; i++) {
            if (valuesEqual(item, l->items.values[i])) {
                found = true;
                break;
            }
        }
    } else if (IS_DICT(container)) {
        ObjDict* d = AS_DICT(container);
        Value outVal;
        if (dictGet(d, item, &outVal)) {
            found = true;
        }
    } else if (IS_STRING(container) && IS_STRING(item)) {
        if (strstr(AS_CSTRING(container), AS_CSTRING(item)) != NULL) {
            found = true;
        }
    }

    if (!found) {
        char* sItem = valueToStringAlloc(item);
        char* sCont = valueToStringAlloc(container);
        runtimeError("AssertionError: %s not found in %s", sItem, sCont);
        free(sItem);
        free(sCont);
    }
    return NONE_VAL;
}

static Value testCaseAssertNotInNative(int argc, Value* args) {
    if (argc < 3) {
        runtimeError("assertNotIn() requires item and container arguments.");
        return NONE_VAL;
    }
    Value item = args[1];
    Value container = args[2];
    bool found = false;

    if (IS_LIST(container)) {
        ObjList* l = AS_LIST(container);
        for (int i = 0; i < l->items.count; i++) {
            if (valuesEqual(item, l->items.values[i])) {
                found = true;
                break;
            }
        }
    } else if (IS_DICT(container)) {
        ObjDict* d = AS_DICT(container);
        Value outVal;
        if (dictGet(d, item, &outVal)) {
            found = true;
        }
    } else if (IS_STRING(container) && IS_STRING(item)) {
        if (strstr(AS_CSTRING(container), AS_CSTRING(item)) != NULL) {
            found = true;
        }
    }

    if (found) {
        char* sItem = valueToStringAlloc(item);
        char* sCont = valueToStringAlloc(container);
        runtimeError("AssertionError: %s unexpectedly found in %s", sItem, sCont);
        free(sItem);
        free(sCont);
    }
    return NONE_VAL;
}

static Value testCaseAssertGreaterNative(int argc, Value* args) {
    if (argc < 3 || !IS_NUMBER(args[1]) || !IS_NUMBER(args[2])) {
        runtimeError("assertGreater() requires two numeric arguments.");
        return NONE_VAL;
    }
    if (!(AS_NUMBER(args[1]) > AS_NUMBER(args[2]))) {
        runtimeError("AssertionError: %g not greater than %g", AS_NUMBER(args[1]), AS_NUMBER(args[2]));
    }
    return NONE_VAL;
}

static Value testCaseAssertLessNative(int argc, Value* args) {
    if (argc < 3 || !IS_NUMBER(args[1]) || !IS_NUMBER(args[2])) {
        runtimeError("assertLess() requires two numeric arguments.");
        return NONE_VAL;
    }
    if (!(AS_NUMBER(args[1]) < AS_NUMBER(args[2]))) {
        runtimeError("AssertionError: %g not less than %g", AS_NUMBER(args[1]), AS_NUMBER(args[2]));
    }
    return NONE_VAL;
}

static Value testCaseAssertAlmostEqualNative(int argc, Value* args) {
    if (argc < 3 || !IS_NUMBER(args[1]) || !IS_NUMBER(args[2])) {
        runtimeError("assertAlmostEqual() requires numeric arguments.");
        return NONE_VAL;
    }
    int places = (argc >= 4 && IS_INT(args[3])) ? (int)AS_INT(args[3]) : 7;
    double tol = pow(10.0, -places);
    double diff = fabs(AS_NUMBER(args[1]) - AS_NUMBER(args[2]));
    if (diff >= tol) {
        runtimeError("AssertionError: %g != %g within %d decimal places",
                     AS_NUMBER(args[1]), AS_NUMBER(args[2]), places);
    }
    return NONE_VAL;
}

// ----------------------------------------------------------------------------
// 2. unittest.main() Test Discovery & Execution Engine
// ----------------------------------------------------------------------------

static Value unittestMainNative(int argc, Value* args) {
    (void)argc; (void)args;
    clock_t t0 = clock();

    int totalTests = 0;
    int passedTests = 0;
    int failedTests = 0;

    printf("\n");

    // Scan vm.globals for TestCase classes
    for (int i = 0; i < vm.globals.capacity; i++) {
        Entry* gEntry = &vm.globals.entries[i];
        if (gEntry->key == NULL || !IS_CLASS(gEntry->value)) continue;

        ObjClass* klass = AS_CLASS(gEntry->value);
        const char* className = klass->name->chars;

        // Check if class has test methods
        for (int m = 0; m < klass->methods.capacity; m++) {
            Entry* mEntry = &klass->methods.entries[m];
            if (mEntry->key == NULL) continue;
            const char* mName = mEntry->key->chars;

            if (strncmp(mName, "test", 4) == 0) {
                totalTests++;

                ObjInstance* inst = newInstance(klass);
                push(OBJ_VAL(inst));
                Value selfVal = OBJ_VAL(inst);

                // Run setUp if defined
                Value setUpVal;
                ObjString* setUpStr = copyString("setUp", 5);
                push(OBJ_VAL(setUpStr));
                if (tableGet(&klass->methods, setUpStr, &setUpVal)) {
                    if (IS_CLOSURE(setUpVal) || IS_FUNCTION(setUpVal)) {
                        ObjClosure* cl = IS_CLOSURE(setUpVal) ? AS_CLOSURE(setUpVal) : newClosure(AS_FUNCTION(setUpVal));
                        push(selfVal);
                        if (vmCall(cl, 0)) run();
                        pop();
                    }
                }
                pop(); // setUpStr

                // Run test method
                printf("%s (%s) ... ", mName, className);
                fflush(stdout);

                Value testMethod = mEntry->value;
                bool testPassed = true;
                if (IS_CLOSURE(testMethod) || IS_FUNCTION(testMethod)) {
                    ObjClosure* cl = IS_CLOSURE(testMethod) ? AS_CLOSURE(testMethod) : newClosure(AS_FUNCTION(testMethod));
                    push(selfVal);
                    if (!vmCall(cl, 0) || run() != INTERPRET_OK) {
                        testPassed = false;
                    }
                    pop();
                } else if (IS_NATIVE(testMethod)) {
                    ObjNative* nat = AS_NATIVE(testMethod);
                    Value nArgs[1] = { selfVal };
                    nat->function(1, nArgs);
                }

                // Run tearDown if defined
                Value tearDownVal;
                ObjString* tdStr = copyString("tearDown", 8);
                push(OBJ_VAL(tdStr));
                if (tableGet(&klass->methods, tdStr, &tearDownVal)) {
                    if (IS_CLOSURE(tearDownVal) || IS_FUNCTION(tearDownVal)) {
                        ObjClosure* cl = IS_CLOSURE(tearDownVal) ? AS_CLOSURE(tearDownVal) : newClosure(AS_FUNCTION(tearDownVal));
                        push(selfVal);
                        if (vmCall(cl, 0)) run();
                        pop();
                    }
                }
                pop(); // tdStr

                pop(); // inst

                if (!testPassed) {
                    failedTests++;
                    printf("FAIL\n");
                } else {
                    passedTests++;
                    printf("ok\n");
                }
            }
        }
    }

    clock_t t1 = clock();
    double elapsed = (double)(t1 - t0) / CLOCKS_PER_SEC;

    printf("\n----------------------------------------------------------------------\n");
    printf("Ran %d tests in %.3fs\n\n", totalTests, elapsed);
    if (failedTests == 0) {
        printf("OK\n");
    } else {
        printf("FAILED (failures=%d)\n", failedTests);
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("total", 5)), INT_VAL(totalTests));
    dictSet(res, OBJ_VAL(copyString("passed", 6)), INT_VAL(passedTests));
    dictSet(res, OBJ_VAL(copyString("failed", 6)), INT_VAL(failedTests));
    dictSet(res, OBJ_VAL(copyString("ok", 2)), BOOL_VAL(failedTests == 0));
    pop();
    return OBJ_VAL(res);
}

static Value unittestSkipNative(int argc, Value* args) {
    const char* reason = (argc >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "Skipped";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_skip", 5)), BOOL_VAL(true));
    dictSet(d, OBJ_VAL(copyString("skipped", 7)), BOOL_VAL(true));
    dictSet(d, OBJ_VAL(copyString("reason", 6)), OBJ_VAL(copyString(reason, (int)strlen(reason))));
    pop();
    return OBJ_VAL(d);
}

static Value unittestSkipIfNative(int argc, Value* args) {
    bool condition = (argc >= 1 && isTruthy(args[0]));
    const char* reason = (argc >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "Skipped";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_skip", 5)), BOOL_VAL(condition));
    dictSet(d, OBJ_VAL(copyString("skipped", 7)), BOOL_VAL(condition));
    dictSet(d, OBJ_VAL(copyString("reason", 6)), OBJ_VAL(copyString(reason, (int)strlen(reason))));
    pop();
    return OBJ_VAL(d);
}

void registerBuiltinUnittest(void) {
    ObjModule* utMod = getOrCreateModule("unittest");

    // TestCase Base Class
    ObjString* tcName = copyString("TestCase", 8);
    ObjClass* tcClass = newClass(tcName);
    push(OBJ_VAL(tcClass));
    tableSet(&utMod->globals, tcName, OBJ_VAL(tcClass));

    defineNativeInTable(&tcClass->methods, "assertEqual", testCaseAssertEqualNative, -1);
    defineNativeInTable(&tcClass->methods, "assertNotEqual", testCaseAssertNotEqualNative, -1);
    defineNativeInTable(&tcClass->methods, "assertTrue", testCaseAssertTrueNative, -1);
    defineNativeInTable(&tcClass->methods, "assertFalse", testCaseAssertFalseNative, -1);
    defineNativeInTable(&tcClass->methods, "assertIsNone", testCaseAssertIsNoneNative, -1);
    defineNativeInTable(&tcClass->methods, "assertIsNotNone", testCaseAssertIsNotNoneNative, -1);
    defineNativeInTable(&tcClass->methods, "assertIn", testCaseAssertInNative, -1);
    defineNativeInTable(&tcClass->methods, "assertNotIn", testCaseAssertNotInNative, -1);
    defineNativeInTable(&tcClass->methods, "assertGreater", testCaseAssertGreaterNative, -1);
    defineNativeInTable(&tcClass->methods, "assertLess", testCaseAssertLessNative, -1);
    defineNativeInTable(&tcClass->methods, "assertAlmostEqual", testCaseAssertAlmostEqualNative, -1);
    defineNativeInTable(&tcClass->methods, "setUp", testCaseNoopNative, 0);
    defineNativeInTable(&tcClass->methods, "tearDown", testCaseNoopNative, 0);

    pop(); // tcClass

    defineNativeInTable(&utMod->globals, "main", unittestMainNative, -1);
    defineNativeInTable(&utMod->globals, "skip", unittestSkipNative, -1);
    defineNativeInTable(&utMod->globals, "skipIf", unittestSkipIfNative, -1);
}

// ----------------------------------------------------------------------------
// 3. CLI Test Command Handler: `rudy test [path] [options]`
// ----------------------------------------------------------------------------

static char* readTestFileToString(const char* path) {
    FILE* f = fopen(path, "rb");
    if (f == NULL) return NULL;
    fseek(f, 0L, SEEK_END);
    long size = ftell(f);
    rewind(f);
    if (size < 0) { fclose(f); return NULL; }
    char* buffer = (char*)malloc((size_t)size + 1);
    if (buffer == NULL) { fclose(f); return NULL; }
    size_t bytesRead = fread(buffer, 1, (size_t)size, f);
    buffer[bytesRead] = '\0';
    fclose(f);
    return buffer;
}

#ifdef _WIN32
#include <windows.h>
static void discoverTestFiles(const char* dir, const char* filter, char files[][256], int* count, int max) {
    char searchPath[MAX_PATH];
    snprintf(searchPath, sizeof(searchPath), "%s\\*", dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(searchPath, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (strcmp(fd.cFileName, ".") == 0 || strcmp(fd.cFileName, "..") == 0) continue;
        char full[MAX_PATH];
        snprintf(full, sizeof(full), "%s/%s", dir, fd.cFileName);
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            discoverTestFiles(full, filter, files, count, max);
        } else {
            size_t len = strlen(fd.cFileName);
            bool isTest = (len > 4 && strcmp(fd.cFileName + len - 4, ".rdy") == 0) &&
                          (strncmp(fd.cFileName, "test_", 5) == 0 ||
                           strncmp(fd.cFileName, "verify_", 7) == 0 ||
                           strstr(fd.cFileName, "_test") != NULL);
            if (isTest) {
                if (filter == NULL || strstr(full, filter) != NULL) {
                    if (*count < max) {
                        strncpy(files[*count], full, 255);
                        files[*count][255] = '\0';
                        (*count)++;
                    }
                }
            }
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
}
#else
#include <dirent.h>
#include <sys/stat.h>
static void discoverTestFiles(const char* dir, const char* filter, char files[][256], int* count, int max) {
    DIR* d = opendir(dir);
    if (!d) return;
    struct dirent* entry;
    while ((entry = readdir(d)) != NULL) {
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) continue;
        char full[1024];
        snprintf(full, sizeof(full), "%s/%s", dir, entry->d_name);
        struct stat st;
        if (stat(full, &st) == 0 && S_ISDIR(st.st_mode)) {
            discoverTestFiles(full, filter, files, count, max);
        } else {
            size_t len = strlen(entry->d_name);
            bool isTest = (len > 4 && strcmp(entry->d_name + len - 4, ".rdy") == 0) &&
                          (strncmp(entry->d_name, "test_", 5) == 0 ||
                           strncmp(entry->d_name, "verify_", 7) == 0 ||
                           strstr(entry->d_name, "_test") != NULL);
            if (isTest) {
                if (filter == NULL || strstr(full, filter) != NULL) {
                    if (*count < max) {
                        strncpy(files[*count], full, 255);
                        files[*count][255] = '\0';
                        (*count)++;
                    }
                }
            }
        }
    }
    closedir(d);
}
#endif

int handleRudyTestCommand(int argc, const char** argv) {
    const char* targetPath = NULL;
    const char* filter = NULL;
    bool verbose = false;
    bool failFast = false;
    bool jsonOutput = false;

    int startIdx = 2;
    if (argc >= 2 && strcmp(argv[1], "-m") == 0) {
        startIdx = 3;
    }

    for (int i = startIdx; i < argc; i++) {
        if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0) {
            verbose = true;
        } else if (strcmp(argv[i], "--fail-fast") == 0) {
            failFast = true;
        } else if (strcmp(argv[i], "--json") == 0) {
            jsonOutput = true;
        } else if (strcmp(argv[i], "-f") == 0 || strcmp(argv[i], "--filter") == 0) {
            if (i + 1 < argc) filter = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: rudy test [path] [options]\n\n");
            printf("Discover and execute Rudy test suites (*.rdy files with unittest).\n\n");
            printf("Options:\n");
            printf("  -v, --verbose        Show detailed execution information\n");
            printf("  -f, --filter <str>   Only run test files matching pattern\n");
            printf("  --fail-fast          Abort on the first failed test file\n");
            printf("  --json               Output test results in JSON format\n");
            printf("  -h, --help           Show this help message\n");
            return 0;
        } else {
            if (targetPath == NULL && argv[i][0] != '-') {
                targetPath = argv[i];
            }
        }
    }

    if (targetPath == NULL) {
#ifdef _WIN32
        DWORD attr = GetFileAttributesA("tests");
        if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY)) {
            targetPath = "tests";
        } else {
            targetPath = ".";
        }
#else
        struct stat st;
        if (stat("tests", &st) == 0 && S_ISDIR(st.st_mode)) {
            targetPath = "tests";
        } else {
            targetPath = ".";
        }
#endif
    }

    char testFiles[256][256];
    int fileCount = 0;

    // Check if targetPath is a single file
    size_t tLen = strlen(targetPath);
    if (tLen > 4 && strcmp(targetPath + tLen - 4, ".rdy") == 0) {
        strncpy(testFiles[0], targetPath, 255);
        fileCount = 1;
    } else {
        discoverTestFiles(targetPath, filter, testFiles, &fileCount, 256);
    }

    if (!jsonOutput) {
        printf("=== Rudy Test Runner ===\n");
        printf("Target Directory : %s\n", targetPath);
        printf("Test Files Found : %d\n\n", fileCount);
    }
    if (verbose) {
        for (int i = 0; i < fileCount; i++) printf("  [file] %s\n", testFiles[i]);
    }

    int filesPassed = 0;
    int filesFailed = 0;
    clock_t totalT0 = clock();

    for (int i = 0; i < fileCount; i++) {
        const char* fPath = testFiles[i];
        clock_t t0 = clock();

        char* src = readTestFileToString(fPath);
        if (src == NULL) {
            if (!jsonOutput) printf("[✗] %s (Could not read file)\n", fPath);
            filesFailed++;
            if (failFast) break;
            continue;
        }

        diagnosticSetCurrentFile(fPath);
        diagnosticSetCurrentSource(src);
        tableSet(&vm.globals, copyString("__name__", 8), OBJ_VAL(copyString("__main__", 8)));
        InterpretResult r = interpret(src);
        diagnosticSetCurrentSource(NULL);
        free(src);

        clock_t t1 = clock();
        double ms = (double)(t1 - t0) * 1000.0 / CLOCKS_PER_SEC;

        if (r == INTERPRET_OK) {
            filesPassed++;
            if (!jsonOutput) {
                printf("[✓] %-40s (%.1f ms)\n", fPath, ms);
            }
        } else {
            filesFailed++;
            if (!jsonOutput) {
                printf("[✗] %-40s (FAILED) (%.1f ms)\n", fPath, ms);
            }
            if (failFast) break;
        }
    }

    clock_t totalT1 = clock();
    double totalSec = (double)(totalT1 - totalT0) / CLOCKS_PER_SEC;

    if (jsonOutput) {
        printf("{\"target\":\"%s\",\"total\":%d,\"passed\":%d,\"failed\":%d,\"duration_sec\":%.3f,\"ok\":%s}\n",
               targetPath, fileCount, filesPassed, filesFailed, totalSec, (filesFailed == 0 ? "true" : "false"));
    } else {
        printf("\n==================================================\n");
        printf("RUDY TEST RUNNER SUMMARY\n");
        printf("==================================================\n");
        printf("Total Files Run  : %d\n", fileCount);
        printf("Passed           : %d\n", filesPassed);
        printf("Failed           : %d\n", filesFailed);
        printf("Total Time       : %.2f seconds\n", totalSec);
        printf("Status           : %s\n", (filesFailed == 0 ? "100% PASSED" : "FAILED"));
        printf("==================================================\n");
    }

    return (filesFailed == 0 ? 0 : 1);
}
