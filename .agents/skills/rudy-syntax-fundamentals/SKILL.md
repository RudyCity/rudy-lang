---
name: rudy-syntax-fundamentals
description: Core Rudy (RudyLang) syntax reference - variables, types, operators, control flow, functions, OOP, comprehensions, pattern matching, lambdas, decorators, context managers, and multi-assignment. Use when writing, reviewing, or refactoring Rudy (.rdy) source code, or when the user asks about Rudy language syntax, semantics, or idioms. Do NOT use for: concurrency/async (use rudy-concurrency), performance/JIT/GPU (use rudy-perf-engineering), stdlib module APIs (use rudy-stdlib), build/CLI tooling (use rudy-tooling), or compiler/VM internals (use rudy-internals).
---

# Rudy Syntax Fundamentals

Reference for the core language surface of **Rudy (RudyLang) v7.7.0**, a
dynamic, bytecode-compiled, Python-inspired language written in pure ANSI C
(C11). This skill covers syntax, semantics, and idioms; for module APIs
see `rudy-stdlib`, for concurrency see `rudy-concurrency`, for tooling
see `rudy-tooling`.

## 1. File-level rules

- **Extension:** `.rdy` (lowercase, four letters: r-d-y).
- **Indentation:** significant whitespace, 4 spaces per level. Tabs and
  spaces must not be mixed on the same line. The lexer tracks an indent
  stack and emits `TOKEN_INDENT` / `TOKEN_DEDENT` automatically.
- **Line endings:** `\n` (LF) is canonical. `\r\n` is accepted on read
  and written to disk unmodified by the formatter.
- **Comments:** `#` starts a line comment, runs to (but not including)
  the newline. There is no block comment. The auto-formatter preserves
  comments verbatim (v7.7.0+).
- **Encoding:** source is read as raw bytes; strings are UTF-8 by
  convention but the lexer operates byte-wise.

```rudy
# canonical file header (optional but conventional)
# ==========================================
# <filename>.rdy - one-line description
# ==========================================
```

## 2. Types and literals

Rudy is dynamically typed. A `Value` is a tagged union over:

| Type        | Literal examples                                 | Notes                                |
|-------------|--------------------------------------------------|--------------------------------------|
| `int`       | `0`, `-42`, `1_000_000`                          | arbitrary precision (C `long long`)   |
| `float`     | `3.14`, `1e-9`, `-0.0`                           | C `double` precision                 |
| `str`       | `"hi"`, `'hi'`, `r"raw"`, `f"{x}"`               | immutable, interned                  |
| `bool`      | `True`, `False`                                  | subclasses of `int` (`True == 1`)    |
| `None`      | `None`                                           | singleton, falsy                     |
| `list`      | `[1, 2, 3]`                                      | dynamic array, homogeneous storage   |
| `dict`      | `{"a": 1, "b": 2}`                               | hash table, any hashable key         |
| `set`       | `{1, 2, 3}`                                      | no `set()` constructor yet; use literal or loop |
| `tuple`     | `(1, 2, 3)` or `1, 2, 3`                         | immutable sequence                   |
| `bytes`     | `b"\x00\x01"`                                    | raw byte array                       |
| `function`  | `def f(): ...`                                   | first-class, closures over upvalues  |
| `class`     | `class C: ...`                                   | instances have `__init__`            |
| `instance`  | `C()`                                            | property / method dispatch           |
| `range`     | `range(10)`, `range(0, 10, 2)`                   | lazy, used in `for in range(...)`    |
| `closure`   | (compiler-generated)                             | function + captured upvalues         |
| `upvalue`   | (compiler-generated)                             | closed-over local                    |

**Truthy / falsy rules:** `None`, `0`, `0.0`, `""`, `[]`, `{}` are
falsy. Everything else is truthy. There is no `__bool__` protocol yet
— wrap in `bool(x)` for explicit conversion.

## 3. Variables and assignment

```rudy
x = 10               # simple
x, y = 1, 2          # tuple unpacking
a, b = b, a          # swap
first, *rest = [1, 2, 3, 4]   # extended unpacking (where supported)
x = y = z = 0        # chained
```

Variables are untyped; types follow the value. A name not yet bound
raises `NameError` at runtime.

## 4. Operators

| Category    | Operators                                     | Notes                                       |
|-------------|-----------------------------------------------|---------------------------------------------|
| Arithmetic  | `+  -  *  /  //  %  **`                       | `//` is floor div, `**` is power            |
| Comparison  | `==  !=  <  <=  >  >=`                        | chained: `1 < x < 10`                        |
| Logical     | `and  or  not`                                | short-circuit, return operands (not bool)   |
| Bitwise     | `&  \|  ^  ~  <<  >>`                         | on ints only                                |
| Walrus      | `:=`                                          | assignment expression (limited contexts)    |
| Membership   | `in  not in`                                  | linear in lists, hash in dicts/sets         |
| Identity    | `is  is not`                                  | pointer equality, mostly for `None`         |
| Subscript   | `a[i]`, `a[i:j]`, `a[i:j:k]`                  | negative indices wrap; slices are copies    |
| Attribute   | `obj.field`                                   | triggers property getter if defined         |
| Ternary     | `a if cond else b`                            | expression-level                            |
| String mult  | `"ab" * 3 == "ababab"`                        | repetition                                  |

**Operator precedence** (high to low, simplified):

```
**           (right-assoc)
unary  - + ~ not
*  /  //  %
+  -
<<  >>
&  ^
|  in not in is is_not < <= > >= == !=
not
and
or
:=  (assignment expression)
```

## 5. Control flow

```rudy
# if / elif / else
if score >= 90:
    print("A")
elif score >= 80:
    print("B")
else:
    print("C")

# ternary
grade = "A" if score >= 90 else "B"

# while
n = 10
while n > 0:
    n = n - 1

# for-in over any iterable
for i in range(10):           # 0..9
    print(i)
for ch in "hello":            # char-by-char
    print(ch)
# Note: tuple unpacking in the for-header (e.g. `for k, v in d.items():`)
# is NOT supported yet. Use index access:
#   i = 0
#   for v in xs:
#       print(i, v); i = i + 1
# (use a counter variable: `i = 0; for x in xs: ... ; i = i + 1`)

# loop control
break                          # exit innermost loop
continue                       # skip to next iteration
pass                           # no-op (required for empty blocks)
```

`range(start, stop, step)` is lazy. `range(n)` is `range(0, n, 1)`.
Negative step reverses iteration.

## 6. Functions

```rudy
def greet(name, greeting):         # NOTE: no default args yet
    return f"{greeting}, {name}!"

# Variadic *args / **kwargs: NOT yet supported in the current
# parser. Pass a list or dict instead if you need it.
#   def variadic(*args, **kwargs):     <-- not supported

def pure(x):                        # type hints are advisory; ignored at runtime
    return x * 2
```

**Closures.** A function captures enclosing locals as upvalues; they
persist after the enclosing frame returns. See `examples/03_functions.rdy`.

**Arguments** are passed by value (objects by reference, primitives
copied). There is **no** default-argument syntax in the current
parser, and **no** keyword-argument call syntax. To emulate default
values, use a sentinel:

```rudy
def append(x, items):                # caller must pass a list (or None)
    if items is None:
        items = []
    items.append(x)
    return items
```

**Keyword args / `**kwargs`**: not supported. All calls are
positional.

## 7. Classes and OOP

```rudy
class Animal:
    def __init__(self, name, sound):
        self.name = name
        self.sound = sound

    def speak(self):
        return f"{self.name} says {self.sound}!"

class Dog(Animal):                     # single inheritance
    def __init__(self, name):
        super().__init__(name, "Woof")

    def fetch(self, item):
        return f"{self.name} fetches {item}!"
```

**Method dispatch** is dynamic; `self` is the first parameter
conventionally. `super()` works for single-inheritance chains.

**Properties** use a decorator-like pattern (no `@property` syntax yet
— define getter and setter as plain methods and assign):

```rudy
class Circle:
    def __init__(self, r):
        self._r = r

    def get_radius(self): return self._r
    def set_radius(self, v):
        if v < 0: raise ValueError("negative radius")
        self._r = v
    radius = property(get_radius, set_radius)
```

**Dunder methods** recognized by the VM: `__init__`, `__str__`,
`__repr__`, `__enter__`, `__exit__`, `__len__`, `__iter__`, `__next__`,
`__eq__`, `__lt__`, `__add__`, etc. See `examples/07_oop_classes.rdy`
and `examples/17_context_managers_with.rdy`.

## 8. Comprehensions and f-strings

```rudy
# list comprehension (full support)
squares = [x*x for x in range(10)]
evens   = [x for x in range(20) if x % 2 == 0]
# (Nested `for ... for ...` is NOT supported; use a nested loop.)

# Note: dict and set comprehensions are NOT supported in the
# current parser. Use a loop or a helper instead:
#   lookup = {}
#   i = 0
#   for w in words:
#       lookup[w] = i
#       i = i + 1
# (iterating a dict's keys with `for k in d:` is supported, but
#  tuple unpacking in the for-header and dict comprehensions are not.)

# f-strings (v3.0+)
name = "Rudy"
print(f"Hello, {name}! 2+2 = {2+2}")
print(f"pi = {3.14159:.2f}")     # format spec (basic)
```

String concatenation with `+` is fine; repeated `+` in a loop is O(n²)
— build a list and `"".join()` it.

## 9. Pattern matching (v3.0+)

```rudy
match code:
    case 200:
        print("OK")
    case 301 | 302:               # OR
        print("redirect")
    case [a, b]:                  # sequence
        print(f"pair {a} {b}")
    case {"id": x}:               # dict
        print(x)
    case _:                       # wildcard
        print("other")
```

`match` works on literals, sequences, dicts, and `_` (wildcard). No
class-pattern matching or guards in current version. See
`examples/13_pattern_matching.rdy`.

## 10. Lambdas, decorators, context managers

```rudy
# lambda (single expression only)
square = lambda x: x * x
add    = lambda a, b: a + b

# decorator (note: no *args/**kwargs in the current parser)
def announce(func):
    def wrapper(x):
        print("calling wrapper")
        return func(x)
    return wrapper

@announce
def cube(n): return n * n * n

# context manager (works on files and any class with __enter__/__exit__)
with open("out.txt", "w") as f:
    f.write("hello\n")

# user-defined context manager
class Session:
    def __enter__(self):  return self
    def __exit__(self):   pass        # no exception info arg
```

See `examples/18_lambdas_and_decorators.rdy` and
`examples/17_context_managers_with.rdy`.

## 11. Multi-assignment and unpacking

```rudy
a, b = 1, 2
x, y, z = [10, 20, 30]
first, *rest = [1, 2, 3, 4]   # first=1, rest=[2,3,4]
a, b = b, a                   # swap
```

Unpacking on the LHS requires the RHS to have matching arity (or
`*rest` to absorb the remainder). See `examples/20_multi_assignment.rdy`.

## 12. Slicing

```rudy
s = "Hello, World"
s[0]      # 'H'
s[-1]     # 'd'   (last)
s[0:5]    # 'Hello'
s[::2]    # 'Hlo ol'
s[::-1]   # 'dlroW ,olleH'

# lists behave identically; slices return new lists (copies)
```

Negative indices wrap. `a[i:j:k]` is `start:stop:step`. Out-of-range
indices in slices are clamped; out-of-range single indices raise
`IndexError`.

## 13. Errors and exceptions

```rudy
try:
    risky()
except ValueError as e:
    print("bad value:", e)
except Exception as e:
    print("oops:", e)
finally:
    cleanup()
```

Rudy has `ValueError`, `TypeError`, `IndexError`, `KeyError`,
`NameError`, `RuntimeError`, `ZeroDivisionError`, `IOError`, and
`Exception` as the base. Custom exceptions are user classes that
inherit `Exception`. See `examples/09_exceptions.rdy`.

## 14. Imports

```rudy
import math
import os.path as p
from json import loads, dumps
from urllib import *                  # wildcard (use sparingly)
```

The package manager (`rudy pkg install <name>`) populates
`rudy_packages/` and adds it to the import path. Use `import` to load
modules; modules are cached after first import.

## 15. Truthy gotchas

- `0` is falsy, but `0.0` is also falsy. Don't compare with `==`; use
  `if not x:` for "is zero or empty".
- `[] == []` is `True`, but `[] is []` is `False` (different objects).
- `None` is a singleton — always use `x is None` / `x is not None`.

## 16. Style conventions

- Functions and variables: `snake_case`.
- Classes: `PascalCase`.
- Constants: `UPPER_SNAKE_CASE` (convention; not enforced).
- Indent: 4 spaces.
- Max line length: 100 chars (informational; `rudy format` does not
  wrap).
- One statement per line.
- Docstrings: triple-quoted strings at the top of `def`/`class`.

`rudy format` (v7.7.0) handles all of the above except line wrapping,
reflow, and the rest of `Rudy style guide` items that are convention
rather than syntax. See `rudy-tooling` for the formatter.

## 17. Quick idiom cheatsheet

| Goal                                         | Rudy                                                  |
|----------------------------------------------|-------------------------------------------------------|
| swap two vars                                | `a, b = b, a`                                         |
| flat-list-of-pairs to dict                   | `dict(pairs)`                                         |
| merge dicts                                  | manual: iterate `a`, then iterate `b`                |
| remove key from dict                         | `d.pop(k, None)` or `del d[k]`                        |
| default-on-miss                              | `d.get(k, default)`                                   |
| iterate with index                           | `i = 0; for v in xs: ... ; i = i + 1` (or `for i in range(len(xs)): v = xs[i]`) |
| any/all                                      | one-line loop with a `found = True` flag             |
| filter                                       | `[x for x in xs if p(x)]`                             |
| sort by key                                  | write a bubble/insertion sort loop (no `list.sort` yet) |
| read all lines                               | `f.readlines()` or `f.read().splitlines()`            |
| unique preserve order                        | iterate and append to a list only if `not in seen`    |
| flatten one level                            | `flat = []; for x in xs: for y in x: flat.append(y)`  |
| length / size                                | `len(x)`                                              |
| string join                                  | `", ".join(parts)`                                    |
| pad left / right                             | `s.ljust(n)`, `s.rjust(n)`, `s.center(n)`            |

For deeper coverage, see the other `rudy-*` skills.
