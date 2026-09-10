#ifndef RUDY_REACT_NATIVE_H
#define RUDY_REACT_NATIVE_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// React Native Runtime & Component Primitives API
// =============================================================================

void initReactNative(void);
void freeReactNative(void);

bool isReactNativeAvailable(void);
const char* getReactNativeVersion(void);
int runReactNativeApp(const char* filePath);

// Factory function returning a rich Dictionary representing the react-native module
Value createReactNativeModule(void);

// Helper constructors for core React Native primitives
Value rnCreateView(Value props, Value children);
Value rnCreateText(Value props, Value children);
Value rnCreateButton(Value props);
Value rnCreateTextInput(Value props);
Value rnCreateImage(Value props);
Value rnCreateScrollView(Value props, Value children);
Value rnCreateTouchableOpacity(Value props, Value children);
Value rnCreateFlatList(Value props);
Value rnCreateActivityIndicator(Value props);

// Helper constructors for React Native APIs
Value rnCreateStyleSheet(Value styles);
Value rnCreatePlatform(void);
Value rnCreateDimensions(void);
Value rnCreateAlert(void);
Value rnCreateAppRegistry(void);

#ifdef __cplusplus
}
#endif

#endif // RUDY_REACT_NATIVE_H
