#ifndef RUDY_JSX_TRANSFORM_H
#define RUDY_JSX_TRANSFORM_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Transpile JSX markup inside a JavaScript/JSX source file into calls to a
 * small runtime helper (__rudy_jsx(tag, props, ...children)) and prepend that
 * helper. Returns a malloc'd buffer the caller frees, or NULL with a message
 * in err. Handles elements, fragments, expression attributes/children and
 * nested markup; TypeScript type syntax is NOT stripped. */
char* jsxTransformSource(const char* source, char* err, size_t errLen);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_JSX_TRANSFORM_H */
