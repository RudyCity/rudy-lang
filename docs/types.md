# Rudy Type System

Rudy is **dynamically typed**: every value carries its type at runtime,
and there is no compile-time type checking. This document is the
**authoritative reference** for how values are represented, how operators
behave across types, and how to convert between them.

## The type lattice

```
            None
             |
            Bool        (subtype of Int)
             |
            Int
             |
           Float
             |
        (numeric tower)

   Str   List   Dict   Object   Tensor   File   Function
```

`isinstance(x, T)` returns `True` if `x` is of type `T` **or a subtype**.
So `isinstance(True, int)` is `True`, but `isinstance(1, bool)` is `False`.

## Built-in types

| Type       | Internal tag  | Mutability | Notes |
|------------|---------------|------------|-------|
| `none`     | `VAL_NONE`    | immutable  | Singleton. |
| `bool`     | `VAL_BOOL`    | immutable  | Subtype of `int`. |
| `int`      | `VAL_INT`     | immutable  | 64-bit signed (`int64_t`). |
| `float`    | `VAL_DOUBLE`  | immutable  | IEEE-754 double. |
| `str`      | `OBJ_STRING`  | immutable  | UTF-8, interned. |
| `list`     | `OBJ_LIST`    | mutable    | Resizable array of `Value`. |
| `dict`     | `OBJ_DICT`    | mutable    | Hash table; key must be hashable. |
| `object`   | `OBJ_INSTANCE`| mutable    | Class instance. |
| `function` | `OBJ_CLOSURE` | immutable  | + `OBJ_NATIVE`, `OBJ_FUNCTION`. |
| `tensor`   | `OBJ_TENSOR`  | mutable    | N-d numeric array, GPU-aware. |
| `file`     | `OBJ_FILE`    | mutable    | Open file handle. |

## Integer arithmetic

* Storage: signed 64-bit (`int64_t`).
* Overflow: **wraps silently**. There is no `OverflowError`. If you need
  arbitrary precision, use the upcoming `bigint` module (planned v7.4).
* Division: `/` always returns `float`. Use `//` for integer (floor) division.
  `7 // 2 == 3`, `-7 // 2 == -4` (floor, not truncation).
* Modulo: `a % b` follows the sign of `b` (Python-compatible):
  `7 % 3 == 1`, `-7 % 3 == 2`, `7 % -3 == -2`.

## Float semantics

* `nan != nan` always (use `math.isnan` to test).
* `nan`, `+inf`, `-inf` are first-class values.
* `int + float` returns `float`.
* `int / int` returns `float` even if the result is mathematically integral.
* Float division by zero raises `RuntimeError`, **not** a `NaN` (different
  from C, same as Python).

## Bool as int

`True` is `1`, `False` is `0`. They participate in arithmetic:

```python
True + True       # 2
False * 100       # 0
```

`isinstance(True, int)` is `True`. `isinstance(1, bool)` is `False`.

## Strings

* Encoding: UTF-8 internally. `len(s)` counts code points, **not** bytes
  (matches Python 3).
* Strings are **immutable**. `s[0] = "x"` raises `TypeError`.
* Concatenation (`+`) creates a new string; do not use in a loop — use
  `"".join(parts)` instead.
* String interning: every distinct literal is interned at compile time
  (one allocation per unique value). `s is t` works for literals.

## Lists

* Resizable array of `Value`. Indexing is O(1).
* `lst[i]` is `0`-indexed. Negative indices wrap (`lst[-1]` is the last
  element). Out-of-range raises `IndexError`.
* `lst[i:j]` returns a new list (shallow copy of the slice).
* `lst.append(x)` is amortized O(1).
* `lst1 + lst2` creates a new list; `lst.extend(other)` mutates in place.

## Dicts

* Hash table. Keys must be hashable (immutable types + objects with
  `__hash__`/`__eq__`).
* Iteration order is **insertion order** (Python 3.7+ behavior).
* `d.get(k, default)` avoids KeyError.
* `d.setdefault(k, v)` returns the existing value or inserts `v`.

## Equality

* `==` is **structural** for built-in types: `1 == 1.0` is `True`,
  `[1, 2] == [1, 2]` is `True`.
* `is` is **identity** (same object in memory). Use it only for `None`,
  `True`, `False`, or when you really mean "same object".
* `NaN == NaN` is `False` (IEEE 754). Use `math.isnan(x)`.

## Type conversions

| Function | Behavior |
|----------|----------|
| `int(x)`        | Truncate float; parse string; error on non-numeric. |
| `float(x)`      | Promote int; parse string. |
| `str(x)`        | Repr-style formatting. |
| `bool(x)`       | False for `None`, `0`, `0.0`, `""`, `[]`, `{}`; True otherwise. |
| `list(x)`       | Materialize any iterable. |
| `tuple(x)`      | Same, but returns a list (Rudy has no separate tuple type). |
| `typeof(x)`     | Returns one of: `"none"`, `"bool"`, `"int"`, `"float"`, `"str"`, `"list"`, `"dict"`, `"object"`, `"function"`, `"tensor"`, `"file"`. |

## Type predicates

| Function | True when |
|----------|-----------|
| `is_none(x)`    | x is None |
| `is_bool(x)`    | x is True or False |
| `is_int(x)`     | x is an int (not a bool — use `is_bool` for that) |
| `is_float(x)`   | x is a float |
| `is_str(x)`     | x is a str |
| `is_list(x)`    | x is a list |
| `is_dict(x)`    | x is a dict |
| `is_callable(x)`| x is a function, method, or built-in |
| `isinstance(x, T)` | x's type is T or a subtype of T (T is a class or type name) |

> **Subtlety:** `is_int(True)` is `False`. If you want "numeric scalar",
> use `is_int(x) or is_float(x) or is_bool(x)`.

## Operator reference

| Op | Operands | Result |
|----|----------|--------|
| `+` | `int+int`, `float+float`, `mixed` | numeric sum |
| `+` | `str+str` | concat |
| `+` | `list+list` | new list |
| `-`, `*` | numeric | product/difference (no `str*int` repeat) |
| `/` | numeric | float division |
| `//`, `%` | numeric | integer floor / modulo |
| `**` | numeric | power (float if either operand is float) |
| `==`, `!=`, `<`, `>`, `<=`, `>=` | comparable | bool |
| `and`, `or`, `not` | bool | short-circuit bool |
| `in` | element, collection | bool |

## Object identity and the generational GC

Every heap object (`str`, `list`, `dict`, `object`, `tensor`, `file`,
`function`, `closure`, `class`) is tracked by the mark-and-sweep
generational GC (`src/memory.c`). The compiler and runtime follow
the **push-then-store** discipline documented in
`include/rudy/memory.h`: before a new object is linked into a parent
container, it is first pushed onto the VM stack so a collection
triggered mid-construction cannot reclaim it.

## When types don't match

Most type errors raise `RuntimeError` with a message that includes
the source line and the offending types:

```text
[line 12] RuntimeError: operand types: int + str
```

Use `try`/`except` (see `examples/09_exceptions.rdy`) to recover.

## See also

* `examples/04_data_structures.rdy` — list, dict, tensor usage.
* `examples/19_random_and_hashlib.rdy` — hashing semantics.
* `include/rudy/object.h` — the canonical type tag enum.
* `include/rudy/value.h` — the `Value` tagged union.
