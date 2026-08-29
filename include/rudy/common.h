#ifndef RUDY_COMMON_H
#define RUDY_COMMON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define RUDY_VERSION "1.0.0"
#define RUDY_NAME "Rudy"

#define UINT8_COUNT (UINT8_MAX + 1)
#define STACK_MAX (256 * 256)
#define FRAMES_MAX 256

// Uncomment for VM execution tracing during debugging:
// #define DEBUG_TRACE_EXECUTION
// #define DEBUG_PRINT_CODE
// #define DEBUG_LOG_GC

#endif // RUDY_COMMON_H
