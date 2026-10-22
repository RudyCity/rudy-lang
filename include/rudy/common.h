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

#define RUDY_VERSION "7.256.0"
#define RUDY_NAME    "Rudy"
#define RUDY_AUTHOR  "Rudy Hermawan"
#define RUDY_EMAIL   "82188919+RudyCity@users.noreply.github.com"

#define UINT8_COUNT (UINT8_MAX + 1)
#define FRAMES_MAX 1024
#define STACK_MAX (FRAMES_MAX * UINT8_COUNT)
#define TRY_HANDLERS_MAX 256

#if defined(__GNUC__) || defined(__clang__)
#  define LIKELY(x)   __builtin_expect(!!(x), 1)
#  define UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#  define LIKELY(x)   (x)
#  define UNLIKELY(x) (x)
#endif

// ---------------------------------------------------------------------------
// Portability shims â€” unify MSVC vs GCC/Clang APIs (fixes I2, I4)
// ---------------------------------------------------------------------------

// _strdup: MSVC built-in; map to POSIX strdup on GCC/Clang
#ifndef _MSC_VER
#  ifndef _strdup
#    define _strdup strdup
#  endif
#endif

// strncasecmp / _strnicmp and _stricmp / strcasecmp: provide both
// names on all platforms
#ifdef _MSC_VER
#  ifndef strncasecmp
#    define strncasecmp _strnicmp
#  endif
#else
#  include <strings.h>   /* strncasecmp/strcasecmp are POSIX, in <strings.h> */
#  ifndef _strnicmp
#    define _strnicmp strncasecmp
#  endif
#  ifndef _stricmp
#    define _stricmp(a, b) strcasecmp((a), (b))
#  endif
#endif

// Note: GC allocation macros (ALLOCATE, FREE, GROW_CAPACITY, GROW_ARRAY,
// FREE_ARRAY) are defined ONLY in memory.h â€” the single authoritative
// source. Do NOT redefine them here. (fixes I1)

#endif // RUDY_COMMON_H


