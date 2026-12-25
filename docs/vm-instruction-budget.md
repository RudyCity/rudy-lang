# VM Instruction Budget

Rudy can enforce a **hard cap on executed VM instructions** for the current
VM. The guard is opt-in and defaults to unlimited.

It is an instruction count, not a wall-clock timeout and not a memory limit.
An exhausted budget ends execution with `INTERPRET_RUNTIME_ERROR`; script
`try ... except` handlers cannot swallow the abort, so untrusted code cannot
continue running with an exhausted budget.

## CLI

```sh
rudy --max-instructions 500000 script.rdy
rudy --max-instructions=500000 script.rdy
rudy run --max-instructions 500000 script.rdy
```

`0` disables the limit. On the normal CLI path a supplied flag overrides the
environment value (including `--max-instructions=0`).

## Environment

```sh
RUDY_MAX_INSTRUCTIONS=500000 rudy script.rdy
```

An unset or empty value, or `0`, means unlimited. Invalid values are ignored
with a warning on stderr. The value is read by `initVM`, so it covers the whole
VM lifetime, including startup init scripts. On the standard CLI path an
explicit `--max-instructions` flag is applied after startup scripts.

## Embedding API

```c
vmSetInstructionLimit(500000);   /* arm: limit 500000, counter := 0 */
InterpretResult result = interpret(source);
if (result == INTERPRET_RUNTIME_ERROR) {
    /* budget exhausted or another runtime error */
}
vmSetInstructionLimit(0);        /* re-arm the VM with no limit */
```

`vmSetInstructionLimit(0)` disables the guard. Every call resets the counter.
After a budget abort, the embedder must call `vmSetInstructionLimit` again
before reusing the VM; the aborted run otherwise keeps returning
`INTERPRET_RUNTIME_ERROR`.

## Semantics

- The counter is charged once per bytecode instruction at the top of `run()`.
- The abort is raised as an unhandled runtime error and is not routed through
  script exception handlers. The CLI maps it to exit status `70`.
- While a budget is active, the trace JIT is suspended so a hot loop cannot
  bypass the interpreter's check. The user-facing `-X no-jit` setting is not
  changed by this suspension.
- The budget applies across nested `run()` calls. It is not reset per
  function call or per `interpret()` call; re-arm it with
  `vmSetInstructionLimit`.

## Verification

```sh
rudy_test --filter=testVmInstructionBudgetSuite
```

The suite covers an exhausted budget inside `try/except`, a normal program
within budget, a tight loop, and re-arming the VM after an abort.
