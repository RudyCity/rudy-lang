# Rudy C-FFI (`import ffi`)

The `ffi` module loads native shared libraries and binds their exported
functions so they can be called directly from Rudy. It is intended for
interfacing with system libraries (Win32, libc, OpenSSL, your own C
extensions) without writing a wrapper module in C.

## Quick start

```python
import ffi

# Load a library
kernel32 = ffi.open("kernel32.dll")  # Windows
# libc = ffi.open("libc.so.6")        # Linux
# libc = ffi.open("libSystem.dylib")  # macOS

# Bind a function
get_pid = ffi.bind(kernel32, "GetCurrentProcessId", "int")

# Call it
pid = ffi.call(get_pid)
print("PID =", pid)
```

## Type tags

`ffi.bind()` accepts a return type and parameter types as string tags.
Supported tags:

| Tag | C type | Notes |
|-----|--------|-------|
| `"int"`   | `int` / `int32_t`  | 32-bit signed. |
| `"long"`  | `long` / `int64_t` | 64-bit on 64-bit platforms. |
| `"uint"`  | `unsigned int`     | 32-bit unsigned. |
| `"ulong"` | `unsigned long`    | 64-bit unsigned on 64-bit. |
| `"float"` | `float`            | 32-bit, promoted to `double` in VM. |
| `"double"`| `double`           | 64-bit. |
| `"ptr"`   | `void*`            | Opaque handle; returned as int. |
| `"str"`   | `const char*`      | Input only. The VM copies the string; callee must not retain. |
| `"void"`  | `void`             | Return only. |

Up to 8 arguments are supported. (`MAX_FFI_ARGS` in `src/builtin.c`.)

## Functions

### `ffi.open(path) -> lib`

Open a shared library. `path` may be:

* An absolute path (`"C:/Windows/System32/kernel32.dll"`).
* A bare filename (`"kernel32.dll"`), in which case the platform
  dynamic loader's search rules apply (PATH on Windows, `LD_LIBRARY_PATH`
  on Linux, `DYLD_LIBRARY_PATH` on macOS).
* `None` (or omitted) to get a handle to the main program symbol table
  (`GetModuleHandle(NULL)` / `RTLD_DEFAULT`).

Raises `RuntimeError` if the library cannot be loaded.

### `ffi.bind(lib, name, return_type [, param_type, ...]) -> func`

Resolve a symbol by name and bind it. Raises `RuntimeError` if the
symbol is not found.

```python
str_len = ffi.bind(libc, "strlen", "long", "str")
```

### `ffi.call(func [, arg, ...]) -> value`

Invoke a bound function. Arguments are coerced from Rudy values:

| Rudy type | Coerced to |
|-----------|-----------|
| `int`   | C `long` (truncated to 32 bits for `"int"`/`"uint"`) |
| `float` | C `double` |
| `str`   | C `const char*` (UTF-8, NUL-terminated, copied internally) |
| `bool`  | C `long` (0 / 1) |
| `none`  | C `(void*)0` for pointer args |
| `list`  | unsupported (raises `TypeError`) |
| `dict`  | unsupported (raises `TypeError`) |

Return values are wrapped back into Rudy values using the declared
return type tag.

### `ffi.close(lib)`

Release the library handle. Optional; the OS reclaims on process exit.

## Safety model

> **FFI has no sandbox.** A script with `import ffi` can call any
> exported symbol in any library it can `dlopen`. This includes
> `system`, `execve`, `LoadLibrary`, `WinExec`, etc. Treat the FFI as
> a system-programming tool, not a sandbox escape.

The runtime enforces the following **partial** safety guarantees:

* **Argument count** is validated against `MAX_FFI_ARGS` (8). Calling
  with more raises a `RuntimeError` before any native code runs.
* **Pointer arguments** (`"ptr"`) require an `int` or `none`. Passing
  a `str` or `list` raises `TypeError`.
* **String arguments** (`"str"`) require a Rudy `str`. The runtime
  copies the bytes into a fresh C buffer, calls the function, then
  frees the buffer. The callee must not retain the pointer.
* **Out-of-range integer arguments** are silently truncated to the
  declared C type. There is no overflow check.

**The runtime does NOT enforce:**

* ABI compatibility. If you say `"int"` for a function that actually
  returns `double`, the bits will be misinterpreted.
* Lifetime of returned pointers. A `char*` returned by the callee is
  treated as a transient `int`; if the callee allocated it, the Rudy
  program is responsible for freeing it (via another FFI call).
* Thread safety. FFI calls happen on the calling thread; if the Rudy
  GIL is held, all actors are blocked for the duration of the call.

## Validation helpers (v7.3+)

To make unsafe FFI use a little safer, two helpers are available:

### `ffi.argcount(func, n)`

Returns `True` if `func` was bound with exactly `n` parameters. Useful
for guarding calls:

```python
if not ffi.argcount(get_pid, 0):
    raise "wrong arity"
pid = ffi.call(get_pid)
```

### `ffi.validate(func)`

Returns `True` if the underlying symbol is still resolvable. Use this
after long pauses to detect library unload (Linux only):

```python
while running:
    if not ffi.validate(get_pid):
        raise "library gone"
    ...
```

## Threading model

FFI calls run on the calling actor's thread. Because the Rudy VM holds
a GIL (`vmGIL`, see `include/rudy/vm.h`), other actors are blocked
during the FFI call. For long-running native calls, release the GIL
manually (planned v7.4).

## Platform notes

* **Windows**: `kernel32.dll`, `user32.dll`, `ws2_32.dll`, `advapi32.dll`
  are always available.
* **Linux**: `libc.so.6` is almost always present; specific minor
  versions vary between distros. Use `pkg-config --libs` to discover
  paths.
* **macOS**: `libSystem.dylib` is the umbrella for libc, libm, and
  the Mach-O dynamic loader.

## Common pitfalls

| Symptom | Cause | Fix |
|---------|-------|-----|
| `RuntimeError: ffi.call() supports at most 8 arguments` | > 8 args | Wrap struct in a pointer. |
| Segfault on call | Wrong return type tag | Use `typeof` to inspect, then re-bind. |
| `OSError: cannot open library` | Wrong path or search dir | Use absolute path or set `LD_LIBRARY_PATH`. |
| Function returns garbage | Wrong arg type tag | Verify the C signature in the header file. |
| String is empty after call | Callee expected UTF-16 (`wchar_t*`) on Windows | Use `"str"` only for ANSI/UTF-8 APIs. |

## See also

* `examples/14_c_ffi.rdy` — Windows + POSIX examples.
* `examples/29_ffi_safety.rdy` — uses `ffi.argcount` and `ffi.validate`.
* `src/builtin.c:1040-1150` — the FFI implementation.
* `include/rudy/builtin.h` — the public FFI surface.
