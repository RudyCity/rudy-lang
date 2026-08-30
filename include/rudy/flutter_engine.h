#ifndef RUDY_FLUTTER_ENGINE_H
#define RUDY_FLUTTER_ENGINE_H

#include "rudy/common.h"
#include "rudy/value.h"

void initFlutterBridge(void);
void freeFlutterBridge(void);

bool isFlutterAvailable(void);
int runDartFile(const char* filePath);

#endif // RUDY_FLUTTER_ENGINE_H
