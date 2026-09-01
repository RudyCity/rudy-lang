# Rudy Language Server Protocol (LSP) Engine (`rudy lsp` / `import lsp`)

Rudy includes a built-in Language Server Protocol daemon adhering to the official **LSP JSON-RPC 2.0** specification, enabling seamless IDE integration with VS Code, Neovim, Emacs, and Helix.

---

## 1. Features Supported

- **Real-Time Static Diagnostics**: Syntax errors and indentation errors are reported live with line and column positions without executing the file.
- **Autocompletion (`textDocument/completion`)**: Keywords, built-in functions (`print`, `len`, `range`), and standard modules (`web`, `pkg`, `actor`, `sqlite3`).
- **Hover Documentation (`textDocument/hover`)**: Type signatures and markdown docstrings.
- **VS Code Extension Bundle**: Located in [`editors/vscode/`](../editors/vscode/).

---

## 2. Using with VS Code

1. Copy or link `editors/vscode` to your VS Code extensions folder:
   - **Windows**: `%USERPROFILE%\.vscode\extensions\rudy-language-support`
   - **macOS / Linux**: `~/.vscode/extensions/rudy-language-support`
2. Open any `.rdy` file in VS Code for syntax highlighting and LSP diagnostics.

---

## 3. Direct Programmatic Syntax Check in Rudy

```python
import lsp

valid_code = "def compute(x):\n    return x * 2\n"
invalid_code = "def broken(\n    return\n"

print("Valid Code Check:", lsp.check(valid_code))     # True
print("Invalid Code Check:", lsp.check(invalid_code)) # False
```
