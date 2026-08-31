#import <Foundation/Foundation.h>

@interface RudyBridge : NSObject

+ (void)initializeVM;
+ (int)evaluateScript:(NSString*)script;
+ (void)destroyVM;

@end