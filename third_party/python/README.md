# Third-Party Python Runtime Libraries

This directory holds pre-packaged or system-extracted CPython dynamic shared libraries (`.dll`, `.so`, `.dylib`) used by RudyLang's Real CPython Dynamic Runtime Loader.

## Directory Layout
- `windows/`: Windows x64 CPython DLLs (`python312.dll`, `python3.dll`).
- `linux/`: Linux x86_64 CPython shared library (`libpython3.so` / `libpython3.12.so`).
- `darwin/`: macOS Apple Silicon / Intel dynamic library (`libpython3.dylib` / `libpython3.12.dylib`).

## Resolution Priority in Rudy (`import py`)
1. **Third-Party Vendored Folder** (`third_party/python/<os>/` or `../third_party/python/<os>/`) — Highest Priority.
2. **Client System Environment** (System PATH, `pyenv`, `%LOCALAPPDATA%`, `PYTHONHOME`, or registry).
3. **Rudy Built-in Simulator Fallback** (Lightweight evaluator for math and basic functions when no CPython is found).
