# Rudy Language Support for Visual Studio Code

This extension provides rich language support, TextMate syntax highlighting, code snippets, and Language Server Protocol (LSP) diagnostics for **Rudy (RudyLang)** (`.rdy`, `.rudy`).

---

## Features

- 🎨 **Full TextMate Syntax Highlighting**: Keywords, decorators, types, control structures, strings (including triple-quoted and `f"..."` interpolated strings), and comments — line (`#`) and nesting C-style block comments (`/* /* nested */ */`).
- ⚡ **Real-Time Language Server (LSP)**: Integrated with `rudy lsp` daemon for autocompletion, hover docs, and static syntax diagnostics.
- 🧩 **Productivity Snippets**: Instant boilerplates for functions, classes, lambdas (`lambda` and `=>` fat-arrow sugar), match/case, try/except, Web REST APIs, Actors, and PyTorch deep learning loops.
- 🛠 **Build Tasks**: Ships a `Rudy: Type check current file (--check)` task (Terminal → Run Build Task…) that pipes the compiler's `--> file:line:col` diagnostics into the Problems panel.
- 📁 **Automatic File Association**: Auto-detects `.rdy` and `.rudy` files.

---

## Installation

### Method 1: Local Linking (Fastest)
Copy or symlink this folder to your VS Code extensions directory:
- **Windows**: `%USERPROFILE%\.vscode\extensions\rudy-language-support`
- **macOS / Linux**: `~/.vscode/extensions/rudy-language-support`

### Method 2: Packaged VSIX
Run `python tools/dev/make_vsix.py` from the repository root (no vsce/npm needed) and install the generated `.vsix` file in VS Code (`Extensions -> Install from VSIX...`).
