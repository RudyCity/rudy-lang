#ifndef RUDY_REPL_H
#define RUDY_REPL_H

#include "rudy/common.h"

void repl(void);
void jsRepl(void);
void runFile(const char* path);
void runString(const char* source);
bool checkAndRunEmbeddedPayload(const char* exePath);

#endif // RUDY_REPL_H
