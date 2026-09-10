#ifndef RUDY_LSP_SERVER_H
#define RUDY_LSP_SERVER_H

#include "rudy/common.h"
#include "rudy/core/value.h"

int runLspServer(void);
int handleLspCommand(int argc, const char* argv[]);

Value createLspModule(void);

#endif // RUDY_LSP_SERVER_H
