#ifndef RUDY_WEB_FRAMEWORK_H
#define RUDY_WEB_FRAMEWORK_H

#include "rudy/common.h"
#include "rudy/value.h"

void initWebFramework(void);
void freeWebFramework(void);

Value createWebModule(void);

bool webAppDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool webContextDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool webRequestDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

#endif // RUDY_WEB_FRAMEWORK_H
