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
  (matches Python 3). `s.len()` / `s.length()` are codepoint counts as well;
  use `bytes_len()` / `len_bytes(s)` for the byte size.
* `for ch in s` iterates code points, so non-ASCII text is handled correctly.
* Strings are **immutable**. `s[0] = "x"` raises `TypeError`.
* Concatenation (`+`) creates a new string; do not use in a loop — use
  `"".join(parts)` instead.
* String interning: every distinct literal is interned at compile time
  (one allocation per unique value). `s is t` works for literals.

## Bytes and bytearray

* `bytes` is an immutable raw byte buffer; `bytearray` is its mutable
  sibling. Both index and slice by **byte** (`blob[0]` is an int 0–255),
  unlike `str`, which indexes code points.
* Binary file I/O is byte-exact:
  `open(path, "rb").read_bytes([n])`, `open(path, "rb").readline_bytes()`,
  and `open(path, "wb").write_bytes(data)`. Legacy
  `open(path, "rb").read()` still returns a codepoint string; use
  `read_bytes()` whenever offsets must be bytes.
* `len_bytes(s)` / `s.bytes_len()` return the UTF-8 byte length of a string;
  `len(s)` stays codepoint-based.
* Python-parity methods on both types: `split`, `rsplit`, `strip`,
  `lstrip`, `rstrip`, `find`, `rfind`, `index`, `rindex`, `startswith`,
  `endswith`, `count`, `replace`, `join`, `partition`, `rpartition`,
  `upper`, `lower`, `title`, `swapcase`, `casefold`, `center`, `ljust`,
  `rjust`, `zfill`, `isalpha`, `isdigit`, `isspace`, `islower`, `isupper`,
  `isascii`, `splitlines`, `expandtabs`, `removeprefix`, `removesuffix`, and
  `decode(codec[, errors])` with `utf-8`, `ascii` or `latin-1` and `errors` =
  `strict` (default), `ignore` or `replace` (U+FFFD for decoding, `?` for
  ASCII/Latin-1 encoding). `partition` / `rpartition` return a 3-tuple.
  `bytes.fromhex()` and `int.from_bytes()` / `int.to_bytes()` are available
  too; `int.from_bytes()` handles buffers of any length (BigInt for >8 bytes).
  `bytearray` adds `append`, `extend`, `clear`, `to_bytes`.
* Slicing a `bytearray` returns a `bytearray`; slicing `bytes` returns
  `bytes`. The two types compare equal by content (`bytearray(b"a") == b"a"`).
* `memoryview(bytes|bytearray|memoryview)` is a live view: `.format`,
  `.itemsize`, `.nbytes`, `.readonly`, `.contiguous`, `len()`, native-endian
  scalar indexing, slicing (a slice — including `mv[::2]` / `mv[::-1]` — is
  another view with a stride), `.tobytes()`, `.tolist()`, `.hex()`,
  `.cast("B"|"b"|"?"|"c"|"H"|"h"|"I"|"i"|"L"|"l"|"Q"|"q"|"f"|"d")`,
  `.toreadonly()` and `.release()`. A view of a bytearray is writable through
  item assignment (including wide formats); a view of bytes is read-only.
  `cast()` requires a contiguous view whose byte length divides the new
  itemsize.
* `struct.unpack("…s", data)` returns **bytes** (CPython parity).
* Formatting: `format(value, spec)` supports `[[fill]align][sign][#][0][,]`
  `[width][.precision][type]` for `s`, `d`, `b`, `o`, `x`, `X`, `c`, `f`,
  `e`, `g`, including `,` thousands grouping; f-strings accept the same spec
  (`f"{x:.2f}"`), `!r`/`!s` conversions and debug `=` fields
  (`f"{x=:.2f}"`). `str.format` / `str.format_map` support positional,
  numbered and named fields with specs and `!r`. `%` formatting supports
  `%s %r %a %d %i %x %X %o %c %f %e %g %%` with flags/width/precision and
  mapping keys (`"%(name)s" % {...}`); `ascii()` escapes non-ASCII
  codepoints (`\xNN`, `\uNNNN`, `\UNNNNNNNN`).
* `sorted()`, `reversed()`, `sum()`, `min()`, `max()`, `any()`, `all()`
  accept any iterable (list, tuple, set, dict, str, bytes, generator).
  Dicts/sets iterate keys, a string iterates code points, and bytes yields
  ints. `min`/`max` accept `key=` and `default=`.
  In the default Rudy dialect `enumerate()`/`zip()` materialize to lists of
  lists for backward compatibility; `--python` mode yields tuples/iterators.
  `itertools.product` / `permutations` / `combinations` return tuples.
* `sys.stdout`, `sys.stderr` and `sys.stdin` expose text `.write(str)` /
  `.read()` / `.readline()` (UTF-8, malformed input becomes U+FFFD) and a
  `.buffer` raw byte stream (`.buffer.read()` / `.readline()` on stdin).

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
* `d.items()` returns `(key, value)` tuples; `d.keys()` / `d.values()` return
  lists. `d.popitem()` removes and returns the most recently inserted pair.
* `dict.fromkeys(iterable, value=None)` builds a dict from keys.
* `d1 | d2` merges dicts (PEP 584); values from `d2` win on duplicate keys.
* `collections.defaultdict(factory)` creates missing keys through `factory`
  (e.g. `defaultdict(list)`), exposed as `defaultFactory` internally so it is
  not counted as an item.
* Sets: `add`, `remove`, `discard`, `pop`, `clear`, `update`, `union`,
  `intersection`, `difference`, `symmetric_difference`, `issubset`,
  `issuperset`, `copy`, and `items()` (elements). Operators `| & - ^` mirror
  the method forms.
* Integer/float helpers: `int.bit_length()`, `int.bit_count()`,
  `float.is_integer()`, `float.as_integer_ratio()`; `int()`, `float()`,
  `bool()`, `str()` accept zero arguments.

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
| `tuple(x)`      | Materialize any iterable into a tuple. |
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
