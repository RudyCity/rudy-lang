# Recursion Limit

Rudy exposes Python-style recursion-limit control for the current VM:

```python
import sys

print(sys.getrecursionlimit())  # 1024
sys.setrecursionlimit(256)
```

`sys.getrecursionlimit()` returns the current call-frame limit as an integer.
`sys.setrecursionlimit(n)` changes it for the current VM lifetime.

## Semantics

- The default is `FRAMES_MAX` (1024), preserving the previous fixed frame
  capacity. Unlike CPython's default of 1000, Rudy cannot grow its frame array,
  so `1024` is also the maximum accepted value.
- A limit below `1` or above `1024` raises `ValueError`.
- A limit at or below the current frame depth raises `RecursionError`.
- When another call would exceed the limit, the VM raises a catchable
  `RecursionError` (diagnostic code `E0902`):

```python
import sys

sys.setrecursionlimit(64)

def recurse():
    return recurse()

try:
    recurse()
except RecursionError:
    print("caught")
```

- The limit survives caught and unhandled exceptions in the same VM. A fresh
  `initVM()` resets it to `1024`.

## Verification

```sh
rudy_test --filter=testRecursionLimitSuite
```

The suite covers the default value, changing and reading the limit, catching
the overflow as `RecursionError`, rejecting invalid values, and resetting on a
new VM.
