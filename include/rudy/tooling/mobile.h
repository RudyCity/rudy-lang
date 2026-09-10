#ifndef RUDY_MOBILE_H
#define RUDY_MOBILE_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

Value mobilePlatformNative(int argCount, Value* args);
Value mobileIsMobileNative(int argCount, Value* args);
Value mobileShowToastNative(int argCount, Value* args);
Value mobileVibrateNative(int argCount, Value* args);
Value mobileGetBatteryNative(int argCount, Value* args);
Value mobileScreenSizeNative(int argCount, Value* args);
Value mobileCameraCaptureNative(int argCount, Value* args);

#endif // RUDY_MOBILE_H