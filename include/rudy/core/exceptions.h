#ifndef RUDY_EXCEPTIONS_H
#define RUDY_EXCEPTIONS_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

// Lifecycle
void initExceptions(void);

// Lookup and Instantiation
ObjClass* getExceptionClass(const char* name);
ObjInstance* newExceptionInstance(const char* className, const char* message);

// Matching
bool vmExceptionMatches(Value exVal, const char* typePattern);
bool vmExceptionMatchesTypeVal(Value exVal, Value typeVal);
bool vmSplitExceptionStar(Value exception, const char* typePattern,
                          Value* matched, Value* remainder);
Value vmAggregateExceptionStar(Value remainder, Value pending);

// Active Exception Stack
void vmPushActiveException(Value exVal);
void vmPopActiveException(void);
Value vmGetActiveException(void);

// Traceback
void vmRecordTraceback(Value exVal);
Value vmGetLastTraceback(void);

#endif // RUDY_EXCEPTIONS_H
