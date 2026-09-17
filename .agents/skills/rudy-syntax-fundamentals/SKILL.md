---
name: rudy-syntax-fundamentals
description: Core Rudy (RudyLang) syntax reference - variables, types, operators, control flow, functions, OOP, comprehensions, pattern matching, lambdas, decorators, context managers, and multi-assignment. Use when writing, reviewing, or refactoring Rudy (.rdy) source code, or when the user asks about Rudy language syntax, semantics, or idioms. Do NOT use for: concurrency/async (use rudy-concurrency), performance/JIT/GPU (use rudy-perf-engineering), stdlib module APIs (use rudy-stdlib), build/CLI tooling (use rudy-tooling), or compiler/VM internals (use rudy-internals).
---

# Rudy Syntax Fundamentals

Reference for the core language surface of **Rudy (RudyLang) v7.94.0**, a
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
- **Multiline & Line Continuation Rules:**
  - **Implicit line continuation (enclosing delimiters):** Any expression,
    condition, or statement wrapped in parentheses `(...)`, square brackets
    `[...]`, or curly braces `{...}` can span multiple lines freely. The lexer
    tracks delimiter depth (`lexer.parenDepth > 0`) and suppresses `NEWLINE`,
    `INDENT`, and `DEDENT` tokens until all delimiters close.
  - **Explicit line continuation (`\`):** Outside delimiters, a trailing
    backslash `\` directly preceding a newline continues the statement on the
    subsequent line without ending the statement.
  - **Multiline string literals:** Triple quotes (`"""..."""` or `'''...'''`)
    span multiple lines verbatim. Supports multiline f-strings (`f"""...{expr}..."""`).
  - **Adjacent string literal concatenation (v7.181.0+):** Multiple adjacent
    string literals enclosed in parentheses `("first " "second")` are merged into
    a single interned string constant at compile time.
  - **No block comments:** Rudy does not have `/* ... */` syntax. Use `#` on
    each line or standalone triple-quoted string statements as docstrings.
  - **Single-expression lambdas:** `lambda x: expr` only accepts a single
    expression. Use `def` functions for multi-statement / multiline bodies.

```rudy
# canonical file header (optional but conventional)
# ==========================================
# <filename>.rdy - one-line description
# ==========================================

# 1. Implicit multiline continuation inside parentheses (...)
total = (base_price
         + tax_amount
         - discount_voucher)

if (user.is_authenticated
    and user.has_permission("editor")
    and not system.is_read_only):
    save_draft()

# 2. Multiline method chaining inside parentheses
result = (data.filter(lambda x: x > 0)
              .map(lambda x: x * 2)
              .to_list())

# 3. Explicit line continuation with backslash \
summary = 100 \
          + 200 \
          + 300

# 4. Multiline triple-quoted strings and f-strings
query = f"""
SELECT id, username, email
FROM users
WHERE status = 'active'
AND role = '{target_role}'
"""

# 5. Adjacent string literal concatenation inside parentheses (v7.181.0+)
banner = ("========================================\n"
          "   RUDY DISTRIBUTED AI KNOWLEDGE ENGINE  \n"
          "========================================")
```

## 2. Types and literals

Rudy is dynamically typed. A `Value` is a tagged union over:

| Type        | Literal examples                                 | Notes                                |
|-------------|--------------------------------------------------|--------------------------------------|
| `int`       | `0`, `-42`, `1_000_000`, `0o755`, `0b1010`, `0xFF` | `0o` octal, `0b` binary, `0x` hex; `_` as digit separator |
| `float`     | `3.14`, `1e-9`, `-0.0`                           | C `double` precision                 |
| `str`       | `"hi"`, `'hi'`, `"""multi"""`, `r"raw"`, `f"{x}"`, `f"""multi {x}"""` | immutable, interned, supports triple quotes and adjacent concat |
| `bool`      | `True`, `False`                                  | subclasses of `int` (`True == 1`)    |
| `None`      | `None`                                           | singleton, falsy                     |
| `list`      | `[1, 2, 3]`                                      | dynamic array, homogeneous storage   |
| `dict`      | `{"a": 1, "b": 2}`                               | hash table, any hashable key         |
| `set`       | `{1, 2, 3}`                                      | literal or `set()` constructor       |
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
â€” wrap in `bool(x)` for explicit conversion.

## 3. Variables and assignment

```rudy
x = 10               # simple
x, y = 1, 2          # tuple unpacking
a, b = b, a          # swap
(a, b) = (1, 2)      # parenthesized unpacking
[x, y] = [10, 20]    # bracketed unpacking
first, *rest = [1, 2, 3, 4]   # extended star unpacking
*head, last = [1, 2, 3, 4]    # leading star
user, (role, sal) = ["Alice", ["Admin", 90000]] # nested structural unpacking
val, = [42]          # single-element trailing comma unpacking
x = y = z = 0        # chained

# Variable type annotations (PEP 526)
age: int = 30        # annotated initialization
name: str = "Alice"  # string annotation
uninit: float        # advisory declaration without value

# Augmented assignment (all six targets)
x += 1          # local variable
x -= 1 ; x *= 2 ; x //= 3 ; x **= 2 ; x %= 7
obj.count += 1  # instance property (read-modify-write)
arr[i] -= 5     # subscript (list or dict)
data["hits"] += 1  # dict subscript
```

Variables are dynamically typed; annotations (`x: int = 10`) are advisory
for static analyzers and tooling. A name not yet bound raises `NameError` at runtime.

## 4. Operators

| Category    | Operators                                     | Notes                                       |
|-------------|-----------------------------------------------|---------------------------------------------|
| Arithmetic  | `+  -  *  /  //  %  **  @`                    | `//` is floor div (`__floordiv__`), `**` power, `@` matmul (`__matmul__`) |
| Comparison  | `==  !=  <  <=  >  >=`                        | chained: `0 <= tok < len(out)` (short-circuit, middle evaluated once) |
| Logical     | `and  or  not`                                | short-circuit, return operands (not bool)   |
| Bitwise     | `&  \|  ^  ~  <<  >>`                         | on ints only                                |
| Walrus      | `:=`                                          | assignment expression (e.g. `if (n := len(xs)) > 3:`) |
| Membership   | `in  not in`                                  | lists, dicts, sets, or class `__contains__`  |
| Identity    | `is  is not`                                  | pointer equality, mostly for `None`         |
| Subscript   | `a[i]`, `a[i:j]`, `a[i:j:k]`                  | negative indices wrap; slices are copies    |
| Attribute   | `obj.field`                                   | triggers property getter or descriptor `__get__` |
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
# for-header tuple unpacking & star rest:
for k, v in pairs:            # bare tuple unpacking
    print(k, v)
for (a, b) in pairs:          # parenthesized tuple
    print(a, b)
for student, *scores in gradebook: # extended star unpacking
    print(student, scores)

# loop control
break                          # exit innermost loop
continue                       # skip to next iteration
pass                           # no-op (required for empty blocks)
```

`range(start, stop, step)` is lazy. `range(n)` is `range(0, n, 1)`.
Negative step reverses iteration.

## 6. Functions

```rudy
def greet(name, greeting="Hello", count=1):
    for i in range(count):
        print(f"{greeting}, {name}!")

# Variadic *args (packed to list) & **kwargs (packed to dict)
def log_event(event_type, *tags, level="INFO", **metadata):
    print(f"[{level}] {event_type} tags={tags} meta={metadata}")

# Default parameter values (scalars, scientific notation, and non-literal collections)
def train_step(data, lr=1e-3, betas=(0.9, 0.95), dims=[64, 64], opts={}):
    return [lr, betas, dims, opts]

# Bare '*' keyword-only parameter marker
def configure(host, port=8080, *, timeout=30, ssl=True):
    return f"{host}:{port} timeout={timeout} ssl={ssl}"

# Keyword argument calls and out-of-order passing
log_event("login", "auth", "security", level="DEBUG", user="alice", ip="127.0.0.1")
configure("localhost", timeout=60)

# Call-site unpacking (*list, **dict)
opts = [1, 2, 3]
extra = {"level": "WARN", "retries": 3}
log_event("retry", *opts, **extra)

def pure(x):                        # type hints are advisory; ignored at runtime
    return x * 2

# Generator delegation (yield from)
def sub_counter():
    yield 10
    yield 20

def main_counter():
    yield 1
    yield from sub_counter()        # delegate to generator
    yield from [30, 40]             # delegate to sequence
    yield 50
```

**Closures & `nonlocal` scoping.** A function captures enclosing locals as upvalues; they
persist after the enclosing frame returns. Use `nonlocal x, y` to rebind enclosing non-global variables. See `examples/03_functions.rdy`.

**Arguments** support positional, positional-only parameters with `/` separator (`def f(a, b, /, c=0, d=0):` â€” calling with `f(a=1)` raises `TypeError`), default values (`def f(x, eps=1e-6)`), non-literal defaults (tuples `betas=(0.9, 0.95)`, lists `[1, 2]`, dicts `{}`), bare `*` keyword-only parameter separators (`def f(a, *, kw=1):`), variadics (`*args`, `**kwargs`), keyword calls (`f(x=10)`), and unpacking (`*list`, `**dict`). Default arguments accept literals of float (including scientific notation like `1e-6`, `1e-8`), int, string, bool, None, and collection literals. Functions and classes support up to 128 parameters (`MAX_FUNCTION_PARAMS = 128`) with full keyword matching and defaults (ideal for machine learning configs and dataclasses). Class constructors and factory functions fully support `**kwargs` forwarding and mixing explicit keywords with unpacked dicts (`f(a=1, **kw)` and `f(**kw, a=1)`). Providing duplicate values for the same parameter raises `TypeError: got multiple values for argument`.

**Scope Isolation**: Prescan of local assignments strictly isolates outer function scopes from keyword arguments passed in calls (`f(config=config)`) and nested `def`/`class` blocks. Global and module-level variables are never unintentionally rebound or shadowed.

**Type Annotations**: Function parameters, return types (`->`), variable declarations (`x: type = val`), class attributes, and record fields support full Python typing syntax:
- Primitive types: `int`, `float`, `str`, `bool`
- Complex generic types: `List[Dict[str, Any]]`, `Optional[Tuple[int, ...]]`, `Callable[[int, str], bool]`
- Return types including `None`: `def f() -> None:`
- Union pipe syntax (PEP 604): `int | str | None`
- Dotted paths & forward references: `typing.List`, `"Node"`

## 7. Classes and OOP

```rudy
class Animal:
    def __init__(self, name, sound):
        self.name  = name
        self.sound = sound
    def speak(self):
        return self.name + " says " + self.sound

class Dog(Animal):
    def __init__(self, name):
        super().__init__(name, "Woof")

# Model configuration with keyword-only arguments and tuple defaults
class Config:
    def __init__(self, d_model=256, n_heads=8, *, dropout=0.1, norm_eps=1e-5):
        self.d_model = d_model
        self.n_heads = n_heads
        self.dropout = dropout
        self.norm_eps = norm_eps

cfg = Config(d_model=512, dropout=0.2)
```

### Managed Properties (`@property`, `@setter`, `@deleter`)

Classes support Python-style managed property descriptors via `@property`,
`@<prop>.setter`, and `@<prop>.deleter`:

```rudy
class Circle:
    def __init__(self, r):
        self._r = r

    @property
    def radius(self):
        return self._r

    @radius.setter
    def radius(self, val):
        if val < 0:
            raise ValueError("negative radius")
        self._r = val

    @radius.deleter
    def radius(self):
        self._r = 0

c = Circle(10)
print(c.radius)     # getter -> 10
c.radius = 25       # setter -> 25
del c.radius        # deleter -> sets _r to 0
```

### Dynamic Attribute & Method Resolution (`__getattr__`)

When an accessed attribute is not found on an instance, class, or property descriptor, Rudy delegates to `__getattr__(self, name)`:

```rudy
class DynamicProxy:
    def __init__(self):
        self.data = {"host": "localhost", "port": 8080}
    def __getattr__(self, name):
        if name in self.data:
            return self.data[name]
        if name == "compute":
            return lambda x: x * 2
        return None

p = DynamicProxy()
print(p.host)            # "localhost" (dynamic property fallback)
print(p.compute(21))     # 42 (dynamic method dispatch)
print(getattr(p, "port")) # 8080
print(hasattr(p, "host")) # True
```

### Python Descriptor Protocol (`__get__`, `__set__`, `__set_name__`)

Classes support custom descriptors for managed properties and attribute validation:

```rudy
class BoundedField:
    def __init__(self):
        self.name = ""
        self.store = {}
    def __set_name__(self, owner, name):
        self.name = name
    def __get__(self, instance, owner):
        if instance is None: return self
        return self.store.get(self.name, 0)
    def __set__(self, instance, value):
        self.store[self.name] = value

class Widget:
    price = BoundedField()
    def __init__(self, p):
        self.price = p
```

### Restricted Attributes (`__slots__`) & Subclass Hooks (`__init_subclass__`)

```rudy
# Restrict instance fields to declared slots (prevents arbitrary attribute assignment)
class Point:
    __slots__ = ['x', 'y']
    def __init__(self, x, y):
        self.x = x
        self.y = y

# Subclass hook called automatically during class inheritance
class PluginBase:
    def __init_subclass__(cls):
        print("Registered subclass:", cls.__name__)
```

### Callable Instances (`__call__`, v7.197.0+)

Class instances can be called directly as functions (`inst(*args, **kwargs)`), with full class inheritance and native method dispatch:

```rudy
class Multiplier:
    def __init__(self, factor):
        self.factor = factor
    def __call__(self, x):
        return self.factor * x

double = Multiplier(2)
print(double(21))  # 42
```

### Custom Iteration Protocol (`__iter__`, `__next__`, v7.197.0+)

Classes can implement custom iterable and iterator objects driving `for ... in` loops, `iter()`, `next(it, default)`, and `list()`:

```rudy
class Countdown:
    def __init__(self, start):
        self.val = start
    def __iter__(self):
        return self
    def __next__(self):
        if self.val <= 0:
            raise StopIteration
        curr = self.val
        self.val -= 1
        return curr

for x in Countdown(3):
    print(x)  # 3, 2, 1

c = Countdown(2)
print(next(c))      # 2
print(next(c))      # 1
print(next(c, -1))  # -1 (default fallback on StopIteration)
```

### Custom Membership Protocol (`__contains__`, v7.197.0+)

Customizes the `in` and `not in` operators (`item in container`):

```rudy
class NumberRange:
    def __init__(self, low, high):
        self.low = low
        self.high = high
    def __contains__(self, item):
        return self.low <= item <= self.high

r = NumberRange(1, 100)
print(50 in r)   # True
print(200 in r)  # False
```

### Operator Overloading & Container Protocols (v7.196.0+)

Classes can customize arithmetic, comparison, and subscripting operators:

```rudy
class Vector:
    def __init__(self, x, y):
        self.x = x
        self.y = y
    def __add__(self, other):
        return Vector(self.x + other.x, self.y + other.y)
    def __eq__(self, other):
        return self.x == other.x and self.y == other.y
    def __lt__(self, other):
        return (self.x**2 + self.y**2) < (other.x**2 + other.y**2)
    def __getitem__(self, idx):
        return self.x if idx == 0 else self.y
    def __setitem__(self, idx, val):
        if idx == 0: self.x = val
        else: self.y = val

v1 = Vector(1, 2)
v2 = Vector(3, 4)
v3 = v1 + v2
print(v3[0], v3[1])  # 4 6
print(v1 < v2)       # True
```

**Dunder methods** recognized by the VM:
- Initialization & lifecycle: `__init__`, `__init_subclass__`, `__slots__`
- String representation: `__str__`, `__repr__`
- Dynamic attributes & descriptors: `__getattr__`, `__get__`, `__set__`, `__set_name__`
- Callable instances: `__call__` (v7.197.0+)
- Iteration: `__iter__`, `__next__` (v7.197.0+)
- Membership: `__contains__` (`in`, `not in`) (v7.197.0+)
- Container subscripting: `__getitem__`, `__setitem__` (v7.196.0+)
- Arithmetic & bitwise: `__add__`/`__radd__`, `__sub__`/`__rsub__`, `__mul__`/`__rmul__`, `__truediv__`/`__rtruediv__`, `__matmul__` (`@`), `__floordiv__` (`//`)
- Comparisons: `__eq__`, `__ne__`, `__lt__`, `__le__`, `__gt__`, `__ge__`
- Context managers: `__enter__`, `__exit__`
- Sequences: `__len__`
See `examples/07_oop_classes.rdy` and `examples/17_context_managers_with.rdy`.

## 8. Comprehensions and f-strings

```rudy
# list comprehension (full support)
squares = [x*x for x in range(10)]
evens   = [x for x in range(20) if x % 2 == 0]

# dict comprehension
sq_dict = {x: x*x for x in range(5)}

# set comprehension
unique_lens = {len(w) for w in ["apple", "banana", "pear"]}

# f-strings
name = "Rudy"
print(f"Hello, {name}! 2+2 = {2+2}")
print(f"pi = {3.14159:.2f}")     # format spec (basic)

# str.format(*args, **kwargs) string formatting
msg = "Hello {}, your score is {score}".format("Alice", score=100)
pos = "{0} + {1} = {0}".format("A", "B")
```

String concatenation with `+` is fine; repeated `+` in a loop is O(nÂ²)
â€” build a list and `"".join()` it. Alternatively use `str.format()` or f-strings.

## 9. Pattern matching (v3.0+)

```rudy
match code:
    case 200:
        print("OK")
    case 301 | 302:               # OR-pattern
        print("redirect")
    case [a, b]:                  # sequence
        print(f"pair {a} {b}")
    case {"id": x}:               # dict
        print(x)
    case Point(x, y):             # class pattern (positional match via attributes)
        print(f"Point at {x}, {y}")
    case Point(x=px, y=py):       # class pattern (keyword attribute match)
        print(f"Point kw {px}, {py}")
    case n if n >= 400:           # variable capture + guard
        print(f"error code: {n}")
    case _ if is_fallback:        # wildcard + guard
        print("fallback")
    case _:                       # catch-all wildcard
        print("other")
```

`match` supports literals, sequences, dicts, class patterns (`case Point(x, y):`
and `case Point(x=px, y=py):`), OR-patterns (`case 1 | 2:`),
condition guards (`case pattern if cond:`), variable captures
(`case n if n > 0:`), and `_` (wildcard). See
`examples/13_pattern_matching.rdy`.

## 10. Lambdas, decorators, context managers

```rudy
# lambda (single expression only)
square = lambda x: x * x
add    = lambda a, b: a + b

# decorator (full *args/**kwargs forwarding)
def announce(func):
    def wrapper(*args, **kwargs):
        print("calling wrapper with:", args, kwargs)
        return func(*args, **kwargs)
    return wrapper

@announce
def cube(n): return n * n * n

# stacked decorators (applied bottom-up: @dec1 applied after @dec2)
@dec1
@dec2
def my_func(): pass

# synchronous context manager (single and multi-resource)
with open("out.txt", "w") as f:
    f.write("hello\n")

# multiple context managers with automatic LIFO cleanup
with open("src.txt", "r") as src, open("dst.txt", "w") as dst:
    dst.write(src.read())

# parenthesized context managers (PEP 617)
with (open("src.txt", "r") as src, open("dst.txt", "w") as dst):
    dst.write(src.read())

# asynchronous context manager (async with)
class AsyncSession:
    async def __aenter__(self): return self
    async def __aexit__(self):  pass
```

See `examples/18_lambdas_and_decorators.rdy` and
`examples/17_context_managers_with.rdy`.

## 11. Multi-assignment and unpacking

```rudy
# Bare multiple assignment & swapping
a, b = 1, 2
a, b = b, a                   # swap variables

# Parenthesized & bracketed unpacking
(lat, lon) = (12.5, 45.8)     # parenthesized tuple
[w, h] = [1920, 1080]         # bracketed list

# Extended iterable unpacking (*rest)
first, *rest = [1, 2, 3, 4]   # first=1, rest=[2, 3, 4]
*head, tail = [10, 20, 30]    # head=[10, 20], tail=30
start, *mid, stop = [10, 20, 30, 40] # mid=[20, 30]
one, *empty = [42]            # empty=[]

# Recursive nested unpacking
user, (role, sal) = ["Alice", ["Engineer", 95000]]
((x1, y1), (x2, y2)) = [[0, 0], [10, 20]]

# Single-element and string unpacking
only, = [42]                  # single-element (trailing comma)
r, g, b = "RGB"               # r='R', g='G', b='B'

# Comprehensions & for-loops
sums = [x + y for x, y in pairs]
scores = [s for name, *s in records]
for name, *scores in gradebook:
    pass

# PEP 448 collection literal unpacking
combined_list = [*a, 99, *b]     # list unpacking
chars = [*'hello']               # unpack string to chars
merged_dict   = {**d1, **d2, "k": v} # dict unpacking
merged_set    = {*s1, *s2, 42}   # set unpacking
```

Unpacking on the LHS supports bare variables, parenthesized tuples `(a, b)`,
bracketed lists `[a, b]`, single-element targets `a, = [1]`, arbitrary
nested targets `a, (b, c) = ...`, and extended iterable unpacking `*rest`.
Comprehensions and for loops also support tuple unpacking.
Collection literals support PEP 448 unpacking (`*` for lists/sets and `**` for dicts).
See `examples/20_multi_assignment.rdy`.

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

## 13. Errors and exceptions (v7.105.0)

Rudy implements a modern, Python 3.12-compatible exception subsystem with a complete class inheritance hierarchy, user subclassing, PEP 678 notes, multi-clause try-except-else-finally, guaranteed finally unwinding, and bare raise.

### Exception Hierarchy

```text
BaseException
â””â”€â”€ Exception
    â”œâ”€â”€ TypeError
    â”œâ”€â”€ ValueError
    â”œâ”€â”€ NameError
    â”‚   â””â”€â”€ UnboundLocalError
    â”œâ”€â”€ AttributeError
    â”œâ”€â”€ ArgumentError
    â”œâ”€â”€ LookupError
    â”‚   â”œâ”€â”€ IndexError
    â”‚   â””â”€â”€ KeyError
    â”œâ”€â”€ ArithmeticError
    â”‚   â”œâ”€â”€ ZeroDivisionError
    â”‚   â””â”€â”€ OverflowError
    â”œâ”€â”€ RuntimeError
    â”‚   â”œâ”€â”€ NotImplementedError
    â”‚   â””â”€â”€ RecursionError
    â”œâ”€â”€ AssertionError
    â”œâ”€â”€ ImportError
    â”‚   â””â”€â”€ ModuleNotFoundError
    â”œâ”€â”€ OSError
    â”‚   â”œâ”€â”€ FileNotFoundError
    â”‚   â”œâ”€â”€ PermissionError
    â”‚   â””â”€â”€ TimeoutError
    â”œâ”€â”€ StopIteration
    â”œâ”€â”€ SyntaxError
    â””â”€â”€ ExceptionGroup
```

### Multi-Clause Try-Except-Else-Finally

```rudy
def process_data(value, mode):
    log = []
    try:
        if mode == 1:
            raise ValueError("invalid value format")
        elif mode == 2:
            raise KeyError("missing required key")
        elif mode == 3:
            # Native runtime errors are caught as standard exception instances
            x = 1 / 0
        else:
            log.append("success")
    except ValueError as e:
        log.append(f"caught value: {e}")
    except (KeyError, IndexError) as e:    # tuple of multiple exception types
        log.append(f"caught lookup: {e}")
    except ZeroDivisionError:              # bare type without variable
        log.append("caught zero division")
    except Exception as e:                 # catch-all standard exceptions
        log.append(f"caught generic: {e}")
    else:
        # Executes ONLY when try completed with no exception
        log.append("in else block")
    finally:
        # ALWAYS executed on normal, caught, or unhandled propagating exit
        log.append("cleanup complete")
    return log
```

### Custom Exception Subclassing & PEP 678 Notes

```rudy
class NetworkError(Exception):
    pass

class TimeoutError(NetworkError):
    pass

# Custom exception instantiation & attributes
err = TimeoutError("gateway timeout after 30s")
assert isinstance(err, TimeoutError)
assert isinstance(err, NetworkError)
assert isinstance(err, Exception)
assert err.message == "gateway timeout after 30s"
assert err.args == ["gateway timeout after 30s"]

# PEP 678: add_note() and __notes__
err.add_note("retried 3 times with exponential backoff")
err.add_note("endpoint: https://api.service.internal:8080")
assert len(err.__notes__) == 2
```

### Bare Raise & Exception Chaining (PEP 3134)

```rudy
# Bare raise (re-raises the currently active exception)
try:
    try:
        raise ValueError("transaction invalid")
    except ValueError:
        # log or partially inspect, then re-raise
        raise
except ValueError as e:
    print("Caught re-raised:", e)

# Exception chaining with raise ... from ...
try:
    int("invalid")
except ValueError as err:
    raise RuntimeError("database operation failed") from err  # err accessible via e.__cause__
```

Gotcha: In multi-clause `except`, clauses are checked sequentially from top to bottom. More specific exceptions (e.g. `ZeroDivisionError`) must precede general base classes (`ArithmeticError`, `Exception`). Native runtime errors (e.g. division by zero, undefined names) are automatically converted into standard exception instances catchable via `try ... except`.
See `examples/09_exceptions.rdy`.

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
- `None` is a singleton â€” always use `x is None` / `x is not None`.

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
| merge dicts                                  | `{**a, **b}` or `a.update(b)`                         |
| unpack into list                             | `[*a, *b, 99]` or `[*"abc"]`                          |
| unpack into set                              | `{*s1, *s2, 42}`                                      |
| generator delegation                         | `yield from sub_gen()` or `yield from seq`            |
| list from generator                          | `list(gen)`                                           |
| variable type annotation                     | `x: int = 42`                                         |
| remove key from dict                         | `d.pop(k, None)` or `del d[k]`                        |
| default-on-miss                              | `d.get(k, default)`                                   |
| ternary conditional                          | `x if cond else y`                                    |
| default parameter value                      | `def f(x, eps=1e-6):`                                 |
| variadic parameters                          | `def f(*args, **kwargs):`                             |
| call unpacking                               | `f(*list_val, **dict_val)`                            |
| iterate with index                           | `for i, v in enumerate(xs):`                          |
| parallel iteration                           | `for a, b in zip(xs, ys):`                            |
| sorted copy (ascending)                      | `sorted(xs)` or `sorted(xs, True)` for descending    |
| in-place sort                                | `xs.sort()` or `xs.sort(reverse=True)`                |
| reverse a list                               | `reversed(xs)` â†’ new list; `xs.reverse()` in-place   |
| apply fn to all elements                     | `map(fn, xs)` â†’ list; or `[fn(x) for x in xs]`       |
| keep elements matching predicate             | `filter(fn, xs)` â†’ list; or `[x for x in xs if p(x)]` |
| any/all test                                 | `any(xs)` / `all(xs)` (accepts list of booleans)      |
| type check                                   | `isinstance(x, MyClass)`                              |
| filter                                       | `[x for x in xs if p(x)]`                             |
| read all lines                               | `f.readlines()` or `f.read().splitlines()`            |
| unique preserve order                        | iterate and append to a list only if `not in seen`    |
| flatten one level                            | `flat = []; for x in xs: for y in x: flat.append(y)` |
| length / size                                | `len(x)`                                              |
| pad left / right                             | `s.ljust(n)`, `s.rjust(n)`, `s.center(n)`            |
| attribute reflection                         | `getattr(o, "k", d)`, `setattr(o, "k", v)`, `hasattr(o, "k")`, `delattr(o, "k")` |
| managed property descriptor                  | `@property`, `@prop.setter`, `@prop.deleter`          |
| delete managed property                      | `del obj.prop` (invokes deleter)                      |
| descriptor protocol                          | `__get__(self, obj, objtype)`, `__set__`, `__set_name__` |
| restricted instance attributes               | `__slots__ = ["x", "y"]`                              |
| subclass hook initialization                 | `def __init_subclass__(cls, **kwargs):`               |
| containment check overload                   | `def __contains__(self, item):` (uses `in` / `not in`) |
| matrix multiply & int division overload      | `def __matmul__(self, other):`, `def __floordiv__:`   |
| walrus assignment expression                 | `while (chunk := f.read(1024)):`                      |
| positional-only parameter separator          | `def f(a, b, /, c, *, d):`                            |
| exception cause chaining                     | `raise CustomError("msg") from original_exc`          |
| class pattern matching                       | `case Point(x, y):` or `case Point(x=a, y=b):`        |
| object inspection                            | `callable(x)`, `issubclass(s, c)`, `id(x)`, `hash(x)`, `repr(x)`, `dir(o)` |
| numeric / conversions                        | `bin(x)`, `oct(x)`, `hex(x)`, `chr(i)`, `ord(c)`, `divmod(a, b)`, `pow(b, e, m)` |
| attach exception diagnostic note             | `err.add_note("diagnostic details")`                  |
| inspect exception notes (PEP 678)            | `err.__notes__` (list of attached strings)            |
| catch multiple exception types               | `except (TypeError, KeyError) as e:`                  |
| re-raise active exception                    | `raise` (bare raise in except block)                  |
| active exception inspection                  | `sys.exc_info()` -> `[type, val, tb]`                 |
| format active exception traceback            | `traceback.format_exc()`                              |

For deeper coverage, see the other `rudy-*` skills.

## 9. Rust-Like Error Handling (v7.254.0+)

Rudy incorporates Rust's paradigm of *fearless error handling* through native `Result` and `Option` primitives in the core VM globals.

### Option & Result Types
- `Some(value)`: Wraps a definite value.
- `Ok(value)`: Wraps a successful result.
- `Err(error)`: Wraps an error object or message.

### Safe Unwrapping
- `unwrap(obj)`: Extracts the value from `Ok` or `Some`. Panics immediately if called on an `Err`.
- `unwrap_or(obj, fallback)`: Extracts the value, or returns `fallback` if `Err` or `None`.
- `unwrap_or_else(obj, callback)`: Extracts the value, or executes the `callback` (lazy evaluation) and returns its result if `Err` or `None`.
- `panic(msg)`: Halts the VM instantly without triggering standard `try/except` chains, similar to Rust's `panic!` macro.

```python
# Pattern Matching over Result
res = Ok("Data connected")

match res['__variant__']:
    case 'Ok':
        print("Success:", unwrap(res))
    case 'Err':
        print("Error:", res['error'])

# Safe extraction with unwrap_or
val = unwrap_or(Err("Network lost"), "Local Cache") # Returns "Local Cache"

# Lazy extraction with unwrap_or_else
val2 = unwrap_or_else(Err("DB Dead"), lambda: reconnect_db())
```
