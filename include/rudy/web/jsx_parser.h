#ifndef RUDY_JSX_PARSER_H
#define RUDY_JSX_PARSER_H

#include "rudy/common.h"

#ifdef __cplusplus
extern "C" {
#endif

// Pratt prefix parser for Native JSX element syntax (<tag prop="val">...</tag>)
void jsxLiteral(bool canAssign);

#ifdef __cplusplus
}
#endif

#endif // RUDY_JSX_PARSER_H
