#ifndef RUDY_PKG_REGISTRY_H
#define RUDY_PKG_REGISTRY_H

#include "rudy/common.h"
#include "rudy/core/value.h"

typedef struct {
    int major;
    int minor;
    int patch;
    char pre[32];
} Semver;

typedef struct {
    char name[64];
    char constraint[64];
    Semver resolvedVersion;
    char checksumSha256[65];
} PkgDependency;

typedef struct {
    char name[64];
    char version[32];
    PkgDependency dependencies[64];
    int dependencyCount;
} PkgManifest;

// Semver Parsing & Comparison
bool parseSemver(const char* str, Semver* out);
int compareSemver(const Semver* a, const Semver* b);
bool satisfiesConstraint(const Semver* version, const char* constraint);

// PubGrub SAT Dependency Solver
bool pkgResolvePubGrub(PkgManifest* manifest, const char* outLockPath);

// Lockfile & Registry Operations
int pkgGenerateLockfile(const char* lockPath, const PkgManifest* manifest);
bool pkgVerifyLockfile(const char* lockPath);
// Task 49: honest registry operations.
// Exit codes: 0 = success (verified work), 1 = genuine failure,
//             2 = NOT_IMPLEMENTED (no remote registry transport).
bool pkgReadManifestField(const char* tomlPath, const char* key, char* out, size_t cap);
int pkgBuildPackageArchive(const char* pkgDir, const char* outPath, char* outSha256Hex, long long* outSize);
int pkgPublishPackage(const char* pkgDir, const char* packageName, const char* version, const char* registryUrl);
int pkgInstallFromRegistry(const char* packageName, const char* registryDir, const char* projectRoot, const char* lockPath, char* outSha256Hex);
int pkgVerifyLockfileEx(const char* lockPath, const char* projectRoot, int* verifiedOut, int* unverifiedOut, int* failedOut);
int pkgSearchRegistry(const char* query, const char* registryUrl);

#endif // RUDY_PKG_REGISTRY_H
