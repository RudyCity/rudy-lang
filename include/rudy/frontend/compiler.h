#ifndef RUDY_COMPILER_H
#define RUDY_COMPILER_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/runtime/vm.h"

ObjFunction* compile(const char* source);
ObjFunction* compileExpression(const char* source);
void markCompilerRoots(void);

#endif // RUDY_COMPILER_H
