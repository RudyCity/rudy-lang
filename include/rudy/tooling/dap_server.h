#ifndef RUDY_DAP_SERVER_H
#define RUDY_DAP_SERVER_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

/* P3-3 (Task 36): Debug Adapter Protocol server (`rudy dap <script.rdy>`).
 *
 * Implements the DAP base protocol (the same Content-Length framing as the
 * LSP, shared from lsp_server.c) with the v1 feature set mapped onto the
 * VM's debug hook:
 *   - launch (single-file), setBreakpoints (line breakpoints, any chunk of
 *     the launched source), configurationDone
 *   - stopped events, continue / next / stepIn / stepOut
 *   - threads, stackTrace, scopes (Locals + Globals), variables
 *   - exited + terminated, disconnect, terminate
 *
 * The VM-facing hook (`vmDebugHook`) is called from the interpreter's
 * dispatch loop while `vm.isDebugging` is set; when no debugger is attached
 * the loop pays one well-predicted NULL-flag branch per instruction. */

int handleDapCommand(int argc, const char* argv[]);
void vmDebugHook(CallFrame* frame);

/* Step modes for the pending resume. */
typedef enum {
    DAP_STEP_NONE = 0,   /* continue to the next breakpoint (or exit) */
    DAP_STEP_IN,         /* stop at the next line change anywhere */
    DAP_STEP_NEXT,       /* stop at the next line change in this frame or shallower */
    DAP_STEP_OUT         /* stop when this frame has returned */
} DapStepMode;

#endif /* RUDY_DAP_SERVER_H */
