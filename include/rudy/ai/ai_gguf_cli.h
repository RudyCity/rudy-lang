#ifndef RUDY_AI_GGUF_CLI_H
#define RUDY_AI_GGUF_CLI_H

#include "rudy/common.h"
#include <stdbool.h>
#include <stddef.h>

bool resolveModelPath(const char* inputPath, char* outPath, size_t outSize);
bool isGgufFile(const char* filePath);
int ggufInspectCli(const char* filePath);
int ggufRunModelCli(const char* filePath, const char* prompt, bool benchMode, int iters);

#endif // RUDY_AI_GGUF_CLI_H
