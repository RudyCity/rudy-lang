# Rudy Build — `rudy build`

The `rudy build` subcommand produces a **self-contained standalone executable**
by appending the compiled bytecode of a `.rdy` script to a copy of the
`rudy` interpreter binary.

## Quick start

```powershell
.\build\Release\rudy.exe build examples\01_hello.rdy -o hello.exe
.\hello.exe
```

Result: a single `.exe` file that runs the script with no other Rudy
artifacts required.

## How it works

The bundler (`buildStandaloneExecutable` in `src/main.c:75`) does five
things:

1. **Compile** the source script to Rudy bytecode (`.rdyc`).
2. **Copy** the running `rudy.exe` binary to the output path.
3. **Append** the serialized bytecode to the end of the copy.
4. **Write** a footer at the very end:
   - 8 bytes: `uint64_t` payload size (little-endian)
   - 8 bytes: ASCII marker `RDYCTAIL`
5. **Done.** No external toolchain is required.

When the bundled binary is run, `checkAndRunEmbeddedPayload`
(`src/repl.c:56`) is called early in `main()`:

1. Open the executable's own file via `GetModuleFileName` (Windows) or
   `/proc/self/exe` (POSIX).
2. Seek to `filesize - 8` and verify the trailing 8 bytes are
   `RDYCTAIL`.
3. Read the `uint64_t` size field, then read the bytecode blob.
4. Deserialize and execute it on the embedded interpreter.

The two paths are mutually exclusive: if the marker is present, the
embedded payload runs; if not, the binary behaves exactly like `rudy`
itself (so you can rename `rudy.exe` to anything and it'll still
work).

## Verified behavior (v7.4.0)

| Test                                              | Result |
|---------------------------------------------------|--------|
| `rudy build examples/01_hello.rdy -o hello.exe`   | ✅ builds 208 KB executable |
| Running `hello.exe` directly                      | ✅ runs embedded script |
| `rudy build examples/06_algorithms.rdy -o alg.exe`| ✅ builds, runs bubble sort + binary search + sieve |
| Bundle size overhead vs. `rudy.exe`               | ~few KB (bytecode only, no source) |

## Platform behavior

| Platform | Output file | Run command |
|----------|-------------|-------------|
| Windows  | `.exe` (PE) | `.\hello.exe` |
| Linux    | ELF binary  | `./hello`    |
| macOS    | Mach-O      | `./hello`    |

The output file **inherits the platform of the host `rudy` binary** that
built it. Cross-compilation is not supported: to build a Windows `.exe`,
you must run `rudy build` on Windows.

## Limitations

* **Platform-specific.** A binary built on Linux will not run on
  Windows, and vice versa.
* **No cross-compilation.** The bundler copies the current interpreter
  verbatim; it does not invoke a toolchain.
* **The whole Rudy stdlib is bundled**, including FFI, actor model,
  asyncio, GPU, JIT, SQLite, regex, and HTTP. This means the bundled
  binary is large (~200 KB) regardless of what the script actually
  uses. Tree-shaking is **not** implemented.
* **No strip.** The bundled binary has full debug symbols. Pass
  `cmake --build build --config Release` first to minimize.
* **No version pinning.** If you distribute a bundle today and the user
  upgrades the `rudy` interpreter on their machine, the embedded
  bytecode still runs unchanged — but bugs in the interpreter will
  affect the bundle.
* **Imports must be resolvable at bundle time.** Scripts that call
  `import` for runtime-loaded modules will still work, but the
  `rudy_modules/` directory must be present next to the bundle
  (or in the search path) at run time.
* **FFI calls require the target library at run time.** If your script
  does `ffi.open("kernel32.dll")`, the bundle needs `kernel32.dll`
  accessible. On Windows this is always true; on Linux/macOS, the
  `.so`/`.dylib` must be on the loader's search path.

## Diagnostic: detecting a bundled binary

A bundled binary can be identified by the last 8 bytes of the file:

```sh
$ tail -c 8 my_app.exe
RDYCTAIL
```

If the marker is present, the binary contains an embedded payload.
The 8 bytes immediately before the marker are a little-endian
`uint64_t` giving the size of the embedded bytecode blob, in bytes.

## Recipe: minimal CI pipeline

```sh
#!/usr/bin/env sh
set -e
cmake -B build -DRUDY_WERROR=ON
cmake --build build --config Release
./build/rudy build src/my_app.rdy -o dist/my_app
./dist/my_app  # smoke test
```

## Recipe: making a "real" distribution

```sh
# 1. Build Rudy in Release mode (strips debug info)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release

# 2. Bundle the script
./build/Release/rudy build src/my_app.rdy -o my_app.exe

# 3. Optionally compress
upx my_app.exe  # if upx is installed
```

The resulting `my_app.exe` is a single file users can download and
run on any compatible machine.

## Security note

Because the bundled binary embeds the **full** Rudy runtime — including
FFI, `os.system`, file I/O, and the network — a bundled binary can do
anything the Rudy interpreter can do. Treat a bundled binary the same
way you treat a compiled C program: do not run untrusted bundles.

## See also

* `docs/ffi.md` — FFI and the `import` system that bundled scripts use.
* `docs/grammar.md` — the syntax of the input language.
* `src/main.c:75-274` — `buildStandaloneExecutable` implementation.
* `src/repl.c:56` — `checkAndRunEmbeddedPayload` implementation.
