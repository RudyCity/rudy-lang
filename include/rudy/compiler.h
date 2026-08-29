#ifndef RUDY_COMPILER_H
#define RUDY_COMPILER_H

#include "rudy/common.h"
#include "rudy/object.h"
#include "rudy/vm.h"

ObjFunction* compile(const char* source);
void markCompilerRoots(void);

#endif // RUDY_COMPILER_H
