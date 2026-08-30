# Rudy Debugger (`rudy --debug`)

The Rudy interactive debugger (codename `rdb`) lets you step through a script
line by line, inspect variables, and set breakpoints. It is built into the
interpreter — no external debugger process is required.

## Launching

```sh
rudy --debug examples/02_control_flow.rdy
```

You will see a `(rdb)` prompt:

```
[RUDY DEBUGGER] Starting script in debug mode: examples/02_control_flow.rdy
(rdb)
```

## Commands

| Command | Effect |
|---------|--------|
| `c`     | **Continue** execution until the next breakpoint or script end. |
| `s`     | **Step into** the current line (function calls included). |
| `n`     | **Next** — run the current line, but don't descend into calls. |
| `p <name>` | **Print** the value of a local or global variable. |
| `l`     | **List** the current source line plus 3 lines of context. |
| `b <line>` | Set a **breakpoint** at the given source line. |
| `q`     | **Quit** — abort execution immediately. |
| `h`     | **Help** — print the command summary. |

## Programmatic breakpoints

Inside a script you can also request a breakpoint from source:

```python
def search(arr, target):
    for i in range(0, len(arr)):
        if arr[i] == target:
            breakpoint()    # drops into the debugger here
            return i
    return -1
```

`breakpoint()` is a no-op unless you launched with `--debug`.

## Sample session

```text
$ rudy --debug examples/02_control_flow.rdy
[RUDY DEBUGGER] Starting script in debug mode: examples/02_control_flow.rdy
(rdb) b 12
Breakpoint 1 set at line 12
(rdb) c
-> line 12:    if i % 3 == 0:
(rdb) p i
i = 9
(rdb) n
-> line 14:    print(i)
(rdb) c
9
-> line 12:    if i % 3 == 0:
(rdb) q
Aborted by user.
```

## Limitations

* The debugger does not yet support **conditional breakpoints** (`b 12 if i > 50`).
* Inspecting **closure-captured variables** (upvalues) requires naming them
  exactly as they appear in the enclosing function; there is no `up`/`down`
  frame navigation yet.
* **Watchpoints** (break when a variable is written) are not implemented.
* Source-line reporting is approximate when a line contains multiple statements
  on the same physical line (e.g. `x = 1; y = 2`).
* The debugger prints only **named** variables; transient stack slots
  (intermediate results of expressions) are not introspectable.

## How it works (implementation note)

The compiler emits an `OP_LINE` opcode at the start of every statement. When
the debugger is active, the VM consults a line→address map and compares the
current `ip` against the breakpoint set on every `OP_LINE`. Stepping
increments a "last reported line" counter and re-enters the prompt whenever
the line changes.

This means **breakpointing has zero overhead** when the debugger is off —
the `OP_LINE` opcode is the only thing emitted, and the debugger dispatch is
guarded by `vm.isDebugging`.

## Roadmap

Planned for v7.4+:

- `w <name>` — **watch** a variable (read or write).
- `bt` — backtrace with upvalue access.
- `eval <expr>` — evaluate an arbitrary expression in the current frame.
- `rudy --debug --remote` — attach to a running script over TCP.
