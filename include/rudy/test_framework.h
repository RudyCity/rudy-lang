#ifndef RUDY_TEST_FRAMEWORK_H
#define RUDY_TEST_FRAMEWORK_H

#include "rudy/common.h"
#include <stdbool.h>

// Built-in unittest module registrar for Rudy scripts
void registerBuiltinUnittest(void);

// CLI test runner command handler: `rudy test [path] [options]`
int handleRudyTestCommand(int argc, const char** argv);

#endif // RUDY_TEST_FRAMEWORK_H
