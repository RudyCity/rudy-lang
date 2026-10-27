# Rudy Debugger (`rudy dap` — Debug Adapter Protocol)

Rudy ships a **Debug Adapter Protocol** adapter: `rudy dap <script.rdy>` speaks
the DAP base protocol (Content-Length framing over stdio, JSON payloads) that
VS Code, Neovim and other DAP clients attach to directly. Breakpoints,
stepping, stack frames, scopes and variable inspection run against the real
VM through a debug hook — there is no separate interpreter.

> Historical note: earlier revisions of this document described an
> interactive terminal debugger (`rudy --debug` with an `(rdb)` prompt).
> That tool never shipped; the DAP adapter is the real, tested
> implementation of the same introspection contract. The `rdb` command
> summary lives on in spirit: `continue`/`next`/`stepIn`/`stepOut`,
> `evaluate` (globals lookup) and `variables` mirror the old `c`/`n`/`s`/
> `p` commands.

## Launching

```sh
rudy dap examples/02_control_flow.rdy
```

The process then speaks DAP on stdio. From VS Code (with the Rudy extension
from `editors/vscode/` installed):

```json
{
  "type": "rudy",
  "request": "launch",
  "name": "Debug Rudy script",
  "program": "${workspaceFolder}/examples/02_control_flow.rdy"
}
```

The extension's `debugAdapter.js` bridges VS Code to `rudy dap`.

## Capabilities (v1)

| Area | Supported |
|------|-----------|
| Launch | single-file `launch` (script path from argv or `program` arg) |
| Breakpoints | line breakpoints (`setBreakpoints`), settable any time, up to 64 |
| Stepping | `continue`, `next`, `stepIn`, `stepOut` |
| Stack | `threads`, `stackTrace` (real VM frames, function names) |
| Scopes | `Locals` (frame slots) and `Globals` (named table entries) |
| Evaluate | `evaluate` resolves globals by exact name (the old `p <name>`) |
| Output | the debuggee's `print` output is forwarded as `output` events — it never corrupts the protocol stream |
| Lifecycle | `configurationDone`, `disconnect`, `terminate`, `exited` + `terminated` events |

### Self-test gates

```sh
rudy dap --selftest                          # 10 in-process checks: bp/step/locals/globals
python tools/dev/dap_session_test.py         # 18-check end-to-end DAP session on
                                             # examples/27_asyncio_coroutines.rdy
```

The session test proves the acceptance path end to end: `initialize` →
`launch` → `setBreakpoints(line 33)` → `configurationDone` → `stopped`
(breakpoint) → `stackTrace` (top frame at line 33) → `scopes`/`variables`
(`task1` visible in Globals) → `evaluate` → clear breakpoints → `continue` →
`exited(0)` + `terminated` → `disconnect`.

## Semantics

- **Arrival semantics**: the current line is tracked on every instruction;
  a breakpoint or step stops on the *first* instruction of each new-line
  arrival. Loop-body re-entries and returns from nested calls to the same
  statement line stop again.
- **Zero overhead when off**: the interpreter's dispatch loop pays one
  well-predicted branch on `vm.isDebugging` per instruction; with no
  debugger attached nothing else runs.
- **Breakpoints are line-based across the launched source**: any chunk
  (module code or function body) whose current line matches stops.

## Limitations (v1)

- **Locals are presented per slot** (`slot N` plus the value; slot 0 shows
  the function name): the compiler does not persist local variable names.
  Named variables are fully available in the Globals scope.
- Since the KI-28 fix (Task 37) `def`/`lambda` statements carry their own
  source line: the closure emit is stamped with the def-site line, so a
  breakpoint set on the `def` line stops when the definition executes.
  `OP_DEFINE_GLOBAL` after the def keeps the natural post-body line, so
  breakpoints on a call line bind exactly as before.
- Re-arriving at a breakpoint line through a *return* stops again — this is
  correct arrival semantics, but means a breakpoint on a call line may fire
  more than once when the callee's machinery re-enters the line.
- Conditional breakpoints, watchpoints and frame navigation (`up`/`down`)
  are not implemented yet.

## How it works

The compiler keeps a per-byte line map (`chunk.lines`). While
`vm.isDebugging` is set, the interpreter's dispatch loop calls
`vmDebugHook(frame)` once per instruction; the hook reads the current line,
decides whether the pending breakpoint/step request matches, and if so
serves DAP requests synchronously (the debuggee is stopped) before letting
the VM resume. Breakpoint/step state lives in the adapter
(`src/tooling/dap_server.c`); the VM only knows the two-line contract:
`isDebugging` + `dbgState`.

## Roadmap

- Named locals (compiler debug info: persist local names per chunk).
- Conditional breakpoints (`b 12 if i > 50`).
- Watchpoints and `up`/`down` frame navigation.
- Multi-file breakpoint filtering (bind breakpoints per imported module).
