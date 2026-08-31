#ifndef RUDY_REPL_H
#define RUDY_REPL_H

#include "rudy/common.h"

void repl(void);
void replWithOptions(bool quiet);
void jsRepl(void);
void runFile(const char* path);
void runFileWithOptions(const char* path, bool skipFirstLine);
void runStdin(bool skipFirstLine);
void runString(const char* source);
bool checkAndRunEmbeddedPayload(const char* exePath);

#endif // RUDY_REPL_H
