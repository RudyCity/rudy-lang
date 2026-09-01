#ifndef RUDY_WEB_FRAMEWORK_H
#define RUDY_WEB_FRAMEWORK_H

#include "rudy/common.h"
#include "rudy/value.h"

void initWebFramework(void);
void freeWebFramework(void);

Value createWebModule(void);

#endif // RUDY_WEB_FRAMEWORK_H
