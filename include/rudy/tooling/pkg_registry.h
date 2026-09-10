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
int pkgPublishPackage(const char* packageName, const char* version, const char* registryUrl);
int pkgSearchRegistry(const char* query, const char* registryUrl);

#endif // RUDY_PKG_REGISTRY_H
