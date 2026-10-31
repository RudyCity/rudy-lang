# Rudy Lang — Modern Expressions

This guide documents the **implemented** language features on the current `master` branch. Rudy includes both Python-style expression syntax and optional Rudy-specific convenience operators. These are not claims of full CPython, JavaScript or TypeScript parity.

## Comprehensions and lazy generators

```python
pairs = [(x, y) for x in [1, 2] for y in [3, 4]]
squares = {x * x for x in range(5) if x % 2 == 0}
lookup = {x: x * 10 for x in [1, 2, 3]}
flattened = [v for row in [[1, 2], [3]] for v in row]
evens = [x for x in range(10) if x > 2 if x % 2 == 0]

g = (x * y for x in [1, 2] for y in [3, 4])
assert next(g) == 3
assert any(x == 4 for x in [1, 2, 3, 4])
```

Comprehension compilation supports at most 6 chained `for` clauses, 8 filters per clause, and 16 unpacked target names per clause. List/set/dict comprehensions build their collections using internal bytecode and are not affected if local variables shadow the `list`, `set` or `dict` builtins. Generator expressions use `yield` and suspend between outputs.

**Important limitation:** an inner generator used as a `for` source can currently be materialized by `OP_ITER`. This means nested generator-source evaluation is not guaranteed to be end-to-end lazy. The normal end of an inner generator is now consumed without raising an unhandled `StopIteration`. Arbitrary custom iterator protocols and `async for` comprehensions are not yet certified.

## Iterable-aware aggregation and composition

```python
assert sum((x for x in [1, 2, 3]), 10) == 16
assert min(x for x in [3, 1, 2]) == 1
assert max((5, 3, 4)) == 5
assert all((True, True)) and any({0, 2})

assert enumerate((x * x for x in [1, 2]), 5) == [[5, 1], [6, 4]]
assert zip((x for x in [1, 2]), [3, 4]) == [[1, 3], [2, 4]]
```

`sum` accepts an optional numeric start. `min` and `max` currently compare numeric values only. `any`, `all`, `sum`, `min`, and `max` accept supported built-in collections and generators. `enumerate` and `zip` accept these iterables but **currently return eager lists**, not Python's lazy iterator objects. `zip` handles up to 32 input iterables and stops at the shortest one.

## Rudy-specific operators and concise functions

```python
value = None
value ??= 15           # assign only if the old variable value is None
assert value == 15
value ??= 99
assert value == 15

fallback = None ?? 12  # existing null-coalescing operator
double = lambda x: x * 2
assert (3 |> double) == 6

def add(x, delta):
    return x + delta

assert (3 |> add(4) |> double) == 14
```

- `??=` is a new nullish-assignment token for variable bindings only; it short-circuits RHS evaluation and preserves all non-`None` values, including `False`, `0` and empty containers. Property/subscript targets are not supported by this token.
- `|>` passes its left operand as the first argument of a named function. It now supports `value |> function(arg1, arg2)` as well as `value |> function` and chained pipes. Keyword arguments, method targets and arbitrary callable expressions on the right of `|>` are not certified.
- Rudy already supports conditional expressions, lambda, walrus `:=`, null coalescing `??`, optional property access `?.`, and arrow-function sugar in their previously supported forms.

## Verification

Windows PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/verify-modern-expressions.ps1
```

Set `-Full` to run the full C regression suite after the standalone interpreter checks. The regression harness includes 224 registered suites, many unrelated to the expression compiler and several requiring real model/CPU resources.

Run a specific new fixture directly with `build/Release/rudy.exe tests/test_modern_operators_and_nullish.rdy`.

### Not yet implemented / not certified

- Fully streaming nested generator sources in the generic `for`/comprehension bytecode.
- General `async for`, `async` comprehensions, `yield from` parity and exhaustive iterator/exception protocol compliance.
- Unrestricted comprehension nesting above the documented compiler bounds.
- General-purpose string/key comparison in `min/max`, fully lazy `zip/enumerate`, and generator support for every existing stdlib function.
- Complete property/subscript nullish-assignment or arbitrary RHS pipeline call expression grammar.
- Full parser fuzz/sanitizer qualification; a successful Windows regression does not certify these domains.
