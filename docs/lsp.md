# Rudy Language Server Protocol (LSP) Engine (`rudy lsp` / `import lsp`)

Rudy includes a built-in **Language Server Protocol** daemon (`rudy lsp`)
adhering to the LSP JSON-RPC 2.0 base protocol over stdio, enabling IDE
integration with VS Code, Neovim, Emacs, and Helix.

> This document now describes the **shipped implementation** (P3-3,
> Task 36). Earlier revisions promised the feature set ahead of the code;
> the sections below match the binary, and the self-test gate pins it.

---

## 1. Features Supported

- **Real-time static diagnostics** (`textDocument/publishDiagnostics`):
  every open/change compiles the buffer in memory — **never executes it** —
  and reports syntax/indentation errors with 0-based line/character ranges.
  Compile errors are captured through the diagnostic collector
  (`src/core/diagnostic.c`), so nothing leaks to stderr. This fires on the
  fuzzer's historical crash classes (broken parens, missing colons,
  unterminated strings, bad dedents) *before* any runtime exists.
- **Hover** (`textDocument/hover`): markdown docs for the real builtin
  catalog (52 entries, verified against `src/stdlib`), keywords, stdlib
  modules, and user symbols scanned from the buffer
  (`def NAME` / `class NAME` / `NAME =`).
- **Completion** (`textDocument/completion`): keywords, builtins, module
  names, user symbols — plus verified per-module members after a `.` trigger
  (`asyncio.run/create_task/sleep/gather`, `json.dumps/loads/...`,
  `math.pi/sqrt/...`, `tensor.zeros/ones/matmul/randn`, ...).
- **Go-to-definition** (`textDocument/definition`): jumps to `def`/`class`
  declarations of the symbol under the cursor within the document.
- **Document sync**: full-text `didOpen`/`didChange`/`didClose`.

## 2. Using with VS Code

The zero-dependency extension in [`editors/vscode/`](../editors/vscode/)
spawns `rudy lsp` and bridges diagnostics, hover, completion and definition
(`extension.js` — no npm build step required).

1. Install the extension:
   - **From VSIX** (packaged): `python tools/dev/make_vsix.py` builds
     `editors/vscode/dist/rudy-language-support-<version>.vsix`; install via
     *Extensions → Install from VSIX...* (13 packaging checks run as part of
     the build).
   - **From source**: copy/link `editors/vscode` to
     `%USERPROFILE%\.vscode\extensions\rudy-language-support`.
2. Open any `.rdy` file — diagnostics, hover, completion and F12
   go-to-definition work out of the box.
3. Configuration: `rudy.serverPath` (default `rudy` on `PATH`) points the
   client at the binary; `rudy.trace.server` logs the session.

## 3. Direct Programmatic Syntax Check in Rudy

```python
import lsp

valid_code = "def compute(x):\n    return x * 2\n"
invalid_code = "def broken(\n    return\n"

print("Valid Code Check:", lsp.check(valid_code))     # True
print("Invalid Code Check:", lsp.check(invalid_code)) # False
```

`lsp.check(source)` compiles silently (no stderr noise) and returns a bool;
`lsp.start()` runs the server loop in-process; `lsp.name`/`lsp.version`
carry the module identity.

## 4. Self-test gate

```sh
rudy lsp --selftest
```

27 in-process checks cover the JSON parser (escapes, `\uXXXX`, surrogate
pairs), URI conversion, the diagnostic pipeline (valid source → 0
diagnostics; 8 broken/crash-class sources → diagnostics with correct
positions), hover/completion/definition behavior, and the silent-compile
`lsp.check` path. `benchmarks/repro_p36_lsp_dap.rdy` drives the same
contract from Rudy code (20 checks).

## 5. Wire notes

- Framing: `Content-Length: N\r\n\r\n<json>` per message on stdio (binary
  mode on Windows). The same shared framing/JSON core powers `rudy dap`.
- Requests answered: `initialize`, `shutdown`, `exit`, `textDocument/*`
  (above). Unknown requests get `-32601`; notifications are ignored.
