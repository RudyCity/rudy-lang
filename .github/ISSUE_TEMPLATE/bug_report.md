---
name: Bug report
about: Report something that doesn't work as documented
title: '[BUG] '
labels: bug
assignees: ''
---

## Summary

One-paragraph description of what went wrong.

## Environment

* **Rudy version:** (run `rudy --version` or check `RUDY_VERSION` in `include/rudy/common.h`)
* **OS:** (Windows 11 / Ubuntu 24.04 / macOS 14 / etc.)
* **CPU:** (x86_64 / arm64)
* **Build configuration:** (Debug / Release; with or without `-DRUDY_WERROR=ON`; with or without `-fsanitize=address`)
* **Support tier:** (T1 Core / T2 AI flagship / T3 Best-effort / unsure — see [SUPPORT.md](../../SUPPORT.md))

## Reproduction

Minimal script (≤ 20 lines) that demonstrates the bug. Put it in a
code block:

```rdy
# your script here
```

## Expected behavior

What you expected to happen.

## Actual behavior

What actually happened. Include the **full** stdout and stderr,
not a summary. If the process crashed, include the stack trace
(if available) and the output of `addr2line -e rudy.exe <addr>`
for each address in the trace.

## Additional context

Anything else that might help: build flags, environment variables,
related issues, workarounds you've found.
