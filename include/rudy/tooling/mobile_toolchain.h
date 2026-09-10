#ifndef RUDY_MOBILE_TOOLCHAIN_H
#define RUDY_MOBILE_TOOLCHAIN_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Mobile CLI Commands
int mobileInitProject(const char* appName, const char* templateType);
int mobileBuildApp(const char* platform, bool isRelease);
int mobileGenerateBridges(const char* targetDir);

// Native API functions for Rudy mobile module
Value mobileToolchainInitNative(int argc, Value* args);
Value mobileToolchainBuildNative(int argc, Value* args);
Value mobileToolchainGenBridgesNative(int argc, Value* args);

#endif // RUDY_MOBILE_TOOLCHAIN_H
