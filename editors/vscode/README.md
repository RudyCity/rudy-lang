# Rudy Language Support for Visual Studio Code

This extension provides rich language support, TextMate syntax highlighting, code snippets, and Language Server Protocol (LSP) diagnostics for **Rudy (RudyLang)** (`.rdy`, `.rudy`).

---

## Features

- 🎨 **Full TextMate Syntax Highlighting**: Keywords, decorators, types, control structures, strings, and comments.
- ⚡ **Real-Time Language Server (LSP)**: Integrated with `rudy lsp` daemon for autocompletion, hover docs, and static syntax diagnostics.
- 🧩 **Productivity Snippets**: Instant boilerplates for functions, classes, Web REST APIs, Actors, and PyTorch deep learning loops.
- 📁 **Automatic File Association**: Auto-detects `.rdy` and `.rudy` files.

---

## Installation

### Method 1: Local Linking (Fastest)
Copy or symlink this folder to your VS Code extensions directory:
- **Windows**: `%USERPROFILE%\.vscode\extensions\rudy-language-support`
- **macOS / Linux**: `~/.vscode/extensions/rudy-language-support`

### Method 2: Packaged VSIX
Run `npx @vscode/vsce package` inside this directory and install the generated `.vsix` file in VS Code (`Extensions -> Install from VSIX...`).
