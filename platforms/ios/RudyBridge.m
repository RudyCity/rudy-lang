#import RudyBridge.h
#include rudy/rudy_embed.h

@implementation RudyBridge

+ (void)initializeVM {
    rudy_init();
}

+ (int)evaluateScript:(NSString*)script {
    return rudy_eval([script UTF8String]);
}

+ (void)destroyVM {
    rudy_free();
}

@end