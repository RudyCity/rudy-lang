#ifndef RUDY_PKG_MANAGER_H
#define RUDY_PKG_MANAGER_H

#include "rudy/common.h"
#include "rudy/core/value.h"

int handlePkgCommand(int argc, const char* argv[]);
int pkgInit(const char* name);
int pkgInstall(const char* pkgName);
int pkgRemove(const char* pkgName);
int pkgList(void);
int pkgRun(const char* scriptName);
int pkgPublish(const char* pkgDir);

Value createPkgModule(void);

#endif // RUDY_PKG_MANAGER_H
