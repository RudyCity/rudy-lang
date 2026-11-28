# Third-Party Python Runtime Libraries

This directory holds pre-packaged or system-extracted CPython dynamic shared libraries (`.dll`, `.so`, `.dylib`) used by RudyLang's Real CPython Dynamic Runtime Loader.

## Directory layout

- `windows/`: Windows x64 CPython 3.12 DLLs (`python312.dll`, `python3.dll`).
- `linux/`: Linux x86_64 CPython shared library (`libpython3.so` / `libpython3.12.so`).
- `darwin/`: macOS Apple Silicon / Intel dynamic library (`libpython3.dylib` / `libpython3.12.dylib`).

## Licensing and provenance

- The Windows DLLs are CPython 3.12 runtime binaries and remain under the
  **Python Software Foundation License Version 2**. The upstream license text
  is included verbatim in [`LICENSE-PSF.txt`](LICENSE-PSF.txt) and must ship
  with any redistribution of these binaries.
- Recorded hashes for the committed Windows DLLs (verify before replacing):

  | File | SHA-256 |
  |---|---|
  | `windows/python312.dll` | `93488FA7E631CC0A2BD808B9EEE8617280EE9B6FF499AB424A1A1CBF24D77DC7` |
  | `windows/python3.dll` | `D52BACA085F88B40F30C855E6C55791E5375C80F60F94057061E77E33F4CAD7A` |

- Linux and macOS entries are placeholders: the loader falls back to the
  system CPython when no vendored library is present. Do not commit a system
  library without recording its version, source and hash here first.
- Provenance: the Windows DLLs come from the official CPython 3.12 Windows
  distribution. When bumping the ABI (for example to 3.13), replace both DLLs,
  update the hashes above, and keep the license text in sync with the
  upstream CPython `LICENSE` file.

## Resolution priority in Rudy (`import py`)

1. **Third-party vendored folder** (`third_party/python/<os>/` or `../third_party/python/<os>/`) — highest priority.
2. **Client system environment** (system PATH, `pyenv`, `%LOCALAPPDATA%`, `PYTHONHOME`, or registry).
3. **Rudy built-in simulator fallback** (lightweight evaluator for math and basic functions when no CPython is found).
