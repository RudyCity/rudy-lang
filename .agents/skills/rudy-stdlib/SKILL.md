---
name: rudy-stdlib
description: Rudy (RudyLang) standard library reference - module-by-module API for math, json, os, sys, time, random, hashlib, sqlite3, re, base64, csv, socket, http, threading, asyncio, actor, jit, gpu, tensor. Use when choosing a stdlib module, looking up a function signature, or writing idiomatic Rudy code that uses built-in facilities. Do NOT use for: core syntax/types (use rudy-syntax-fundamentals), async/threading/actor deep dive (use rudy-concurrency), performance/JIT/GPU tuning (use rudy-perf-engineering), CLI/build (use rudy-tooling), or compiler/VM internals (use rudy-internals).
---

# Rudy Standard Library Reference (v7.94.0)

Reference for the Rudy standard library: pure-C implemented modules shipped with the interpreter. All modules are imported with `import <name>` unless marked built-in.

## math

Numerical and trigonometric primitives backed by libm.

Function | Description
---|---
`math.sqrt(x)` | Square root of x
`math.pow(x, y)` | x raised to power y
`math.sin(x)` / `cos` / `tan` | Trigonometric (radians)
`math.asin` / `acos` / `atan` / `atan2` | Inverse trig
`math.floor` / `ceil` / `round` | Rounding helpers
`math.log` / `log2` / `log10` / `exp` | Logarithms / exponent
`math.prod(iterable[, start])` | Product of elements in iterable
`math.dist(p, q)` | Euclidean distance between points p and q
`math.gcd(a, b)` / `math.lcm(a, b)` | Greatest common divisor / Least common multiple
`math.factorial(n)` | Factorial of n
`math.comb(n, k)` / `math.perm(n, k)` | Combinations / Permutations
`math.degrees(rad)` / `math.radians(deg)` | Angle conversions
`math.abs(x)` | Absolute value
`math.pi` / `math.e` / `math.inf` / `math.nan` | Constants

```rudy
import math
print(math.sqrt(144.0))
print(math.sin(math.pi / 2.0))
```

Gotcha: all trig functions take/return radians, not degrees.

## json

Encode/decode JSON to and from Rudy dicts and lists.

Function | Description
---|---
`json.dumps(obj)` | Serialize Rudy object to JSON string
`json.loads(s)` | Parse JSON string into Rudy object
`json.parse(s)` | Alias for `loads`
`json.stringify(obj)` | Alias for `dumps`

```rudy
import json
data = {"language": "Rudy", "version": "7.7.0", "fast": True}
jsonString = json.dumps(data)
parsed = json.loads(jsonString)
print(parsed["language"])

# Scientific notation floats and model weights roundtrip (v7.99.1+)
weights = {"tensors": [1.23e-4, 5.67e+8, -2.5e-2]}
restored = json.loads(json.dumps(weights))
print(restored["tensors"][0])
```

Gotcha: `loads` returns Rudy primitives (dict, list, str, int, float, bool, None), not Python types. Bare JSON `null` becomes Rudy `None`. Scientific notation floating-point numbers (`1e-4`, `2.5E+3`) are fully supported by `loads()` without truncation or loss (v7.99.1+).

## os

Filesystem, process, and environment access.

Function | Description
---|---
`os.getcwd()` | Current working directory
`os.chdir(path)` | Change working directory
`os.listdir(path)` | List directory entries
`os.mkdir(path)` | Create one directory
`os.makedirs(path)` | Create directories recursively
`os.remove(path)` / `os.unlink(path)` | Delete a file
`os.rmdir(path)` | Remove empty directory
`os.rename(a, b)` | Rename or move path
`os.path.join(*parts)` | Join path segments with separator
`os.path.exists(p)` | True if path exists
`os.path.isfile(p)` / `os.path.isdir(p)` | Path type test
`os.path.basename(p)` / `os.path.dirname(p)` | Path component
`os.environ` | Dict of process environment variables
`os.getenv(k, default)` | Look up env var with default
`os.system(cmd)` | Run shell command (returns exit status)
`os.name` | OS name string ("nt", "posix", ...)

```rudy
import os
print(os.getcwd())
print(os.listdir("."))
os.makedirs("out/logs", exist_ok=True)
```

Gotcha: `mkdir` and `makedirs` raise on existing paths unless wrapped; `os.environ` is a live dict - mutating it changes the process environment.

## sys

Interpreter and runtime introspection.

Function | Description
---|---
`sys.argv` | List of CLI args (`sys.argv[0]` is script path)
`sys.exit(code)` | Terminate with status code
`sys.path` | List of module search paths
`sys.stdin` / `sys.stdout` / `sys.stderr` | Standard streams
`sys.version` | Rudy interpreter version string
`sys.platform` | Platform identifier ("win32", "linux", "darwin")
`sys.exc_info()` | Return `[type, value, traceback]` during active exception handling, or `[None, None, None]`

```rudy
import sys
print(sys.version)
print(sys.argv)

try:
    raise ValueError("demo error")
except ValueError:
    exc_type, exc_val, tb = sys.exc_info()
    print("Caught:", exc_type.__name__, str(exc_val))

sys.exit(0)
```

Gotcha: `sys.exit` raises `SystemExit`-style termination; cleanup hooks (finalizers) still run, but the call does not return.

## time

Wall-clock and monotonic time plus formatting.

Function | Description
---|---
`time.time()` | Unix timestamp in seconds (float)
`time.sleep(s)` | Block the current task for s seconds
`time.clock()` | Monotonic clock value (seconds, for measuring intervals)
`time.mktime(struct)` | Convert local time struct to unix timestamp
`time.localtime(t)` | Local time as struct (`tm_year`, `tm_mon`, ...)
`time.gmtime(t)` | UTC time as struct
`time.strftime(fmt, t)` | Format struct using strftime codes

```rudy
import time
now = time.time()
struct = time.localtime(now)
print(time.strftime("%Y-%m-%d %H:%M:%S", struct))
```

Gotcha: `time.sleep` blocks the calling thread/task; in async code prefer `asyncio.sleep`. `time.clock` is monotonic, not wall-clock.

## random

Pseudo-random number generation (seedable, deterministic).

Function | Description
---|---
`random.seed(n)` | Seed the PRNG
`random.random()` | Float in [0, 1)
`random.randint(a, b)` | Integer in [a, b] inclusive
`random.uniform(a, b)` | Float in [a, b]
`random.choice(seq)` | Single random element
`random.shuffle(list)` | In-place shuffle (mutates list)
`random.sample(seq, k)` | k unique elements (list)

```rudy
import random
random.seed(42)
cards = [1, 2, 3, 4, 5]
random.shuffle(cards)
print(random.choice(cards))
```

Gotcha: `random.shuffle` mutates in place and returns `None`. `random` is not cryptographically secure - use a crypto library for security-sensitive code.

## hashlib

Cryptographic and non-cryptographic hash digests.

Function | Description
---|---
`hashlib.sha256(data)` | SHA-256 digest object
`hashlib.md5(data)` | MD5 digest object
`hashlib.sha1(data)` | SHA-1 digest object

Each digest object supports:
Method | Description
---|---
`.hexdigest()` | Hex string of the digest
`.digest()` | Raw bytes of the digest

```rudy
import hashlib
h = hashlib.sha256("RudyLang-v7.7.0")
print(h.hexdigest())
```

Gotcha: digest objects print directly in Rudy's representation (you can `print(h)`); call `.hexdigest()` only when you need the explicit hex form.

## sqlite3

Embedded SQL database engine.

Function | Description
---|---
`sqlite3.connect(path)` | Open database (use `":memory:"` for in-memory DB)
`conn.execute(sql, [params])` | Execute a statement (no rows)
`conn.query(sql, [params])` | Run query, return list of row dicts
`conn.close()` | Close the connection
`with sqlite3.connect(path) as conn:` | Context manager auto-close

```rudy
import sqlite3
db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE users (id, name, role)")
db.execute("INSERT INTO users (id, name, role) VALUES (?, ?, ?)", [1, "Alice", "Engineer"])
for u in db.query("SELECT * FROM users WHERE role = ?", ["Engineer"]):
    print(u)
```

Gotcha: parameters use `?` placeholders and are passed as a Rudy list - do not interpolate values into the SQL string (SQL-injection risk).

## re

Regular expression engine powered by a Pike VM bytecode engine.

Function | Description
---|---
`re.match(pattern, string)` | Match at start; returns `re.Match` or `None`
`re.search(pattern, string)` | Search anywhere; returns `re.Match` or `None`
`re.findall(pattern, string)` | List of all matching substrings (or captured groups)
`re.sub(pattern, repl, string, count=0)` | Replace occurrences of pattern with repl
`re.split(pattern, string)` | Split string by regex pattern
`re.escape(string)` | Escape regex special characters in string

### `re.Match` Object Methods

Method / Attribute | Description
---|---
`m.group([n=0])` | Matched substring for group `n` (`0` is full match)
`m.groups()` | List of all captured group substrings `['group1', 'group2', ...]`
`m.span([n=0])` | Two-element list `[start, end]` of group indices
`m.start([n=0])` | Starting offset index of match/group
`m.end([n=0])` | Ending offset index of match/group
`m.string` | Target string passed to match/search

Pattern syntax: `\d` `\D` `\w` `\W` `\s` `\S` `.` `*` `+` `?` `*?` `+?` `??` `^` `$` `[abc]` `[a-z]` `[^abc]` `(group)` `(?:non-capturing)` `|`.

```rudy
import re

m = re.match(r"(\w+)-(\d+)", "order-429")
if m:
    print(m.group())     # "order-429"
    print(m.group(1))    # "order"
    print(m.group(2))    # "429"
    print(m.groups())    # ['order', '429']
    print(m.span())      # [0, 9]

items = re.findall(r"\d+", "INV-101, INV-205, INV-999")
print(items)             # ['101', '205', '999']
```

Gotcha: use `r"..."` raw strings for patterns so backslashes (`\w`, `\d`, `\s`) are not double-escaped by Rudy.

## base64

Binary-to-text encoding.

Function | Description
---|---
`base64.b64encode(s)` | Standard Base64 encode
`base64.b64decode(s)` | Standard Base64 decode
`base64.urlsafe_b64encode(s)` | URL-safe variant (`-` and `_`)
`base64.urlsafe_b64decode(s)` | URL-safe decode

```rudy
import base64
encoded = base64.b64encode("RudyLang-v7.7.0")
print(base64.b64decode(encoded))
```

Gotcha: inputs may be str or bytes; outputs are str unless raw bytes are requested. URLs and filenames need `urlsafe_*` to avoid `+` and `/`.

## csv

Comma-separated values reader and writer.

Function | Description
---|---
`csv.reader(iterable)` | Iterate rows (list of strings) from iterable of strings
`csv.writer(rows)` | Serialize an iterable of rows back to CSV text
`csv.DictReader(iterable)` | Iterate rows as dicts (first row = header)
`csv.DictWriter(file, fieldnames)` | Write dicts as rows

```rudy
import csv
csv_data = "id,name\n101,Alice\n102,Bob"
for row in csv.reader(csv_data):
    print(row)
```

Gotcha: `csv.reader` returns strings only - cast with `int()`/`float()` if columns are numeric. `writer` returns a CSV string you can `print` or `writeFile`.

## socket (concurrency: see also rudy-concurrency)

TCP and UDP sockets. For event-loop / async usage see the `rudy-concurrency` skill.

Function | Description
---|---
`socket.tcp_connect(host, port)` | Open TCP connection, return sock
`socket.tcp_listen(host, port)` | Bind and listen, return server sock
`socket.accept(server)` | Accept client, return (sock, addr)
`socket.send(sock, bytes)` | Send data
`socket.recv(sock, n)` | Receive up to n bytes
`socket.close(sock)` | Close socket
`socket.udp_send(host, port, data)` | One-shot UDP send
`socket.udp_recv(host, port, bufsize)` | One-shot UDP recv

```rudy
import socket
s = socket.tcp_connect("example.com", 80)
socket.send(s, "GET / HTTP/1.0\r\nHost: example.com\r\n\r\n")
print(socket.recv(s, 4096))
socket.close(s)
```

Gotcha: `recv` may return fewer bytes than requested; loop until you have the full payload. `tcp_listen` does not auto-bind to a wildcard - pass a host explicitly (e.g., `"0.0.0.0"`).

## http

HTTP client built on the socket layer.

Function | Description
---|---
`http.get(url)` | GET request; returns dict with `status`, `ok`, `headers`, `body`
`http.get_headers(url)` | GET request; returns dict of response headers

```rudy
import http
response = http.get("http://example.com/")
print(response["status"], response["ok"])
print(len(response["body"]))
```

Gotcha: `http.get` returns a dict - not a bytes object. Inspect `response["body"]` (a string) for content. HTTPS support depends on the build; falls back to plaintext TCP for unverified certs.

## web (Micro-Web Framework & Enterprise Guards)

High-performance micro-web framework with Hono & Express parity, composable middlewares, and enterprise security guards.

Function / Factory | Description
---|---
`web.App()` | Creates a new web application instance
`web.Group(prefix)` | Creates a scoped route group
`web.cors([opts])` | CORS middleware (Origin, Methods, Headers, Credentials)
`web.logger()` | HTTP access logger middleware with request latency
`web.timing()` | `Server-Timing` header middleware
`web.secure_headers()` | HTTP security headers (CSP, HSTS, X-Frame-Options)
`web.jwt_auth(secret, [alg])` | Built-in RFC 7519 HMAC-SHA256 JWT auth guard (injects `jwt_payload`, `user_id`)
`web.request_id()` | Monotonic `X-Request-Id` correlation tracing guard (injects `request_id`)
`web.ip_filter(opts)` | Client IP whitelist/blacklist access guard (`allow`, `deny`)
`web.bearer_auth(token)` | Static Bearer token authentication guard
`web.basic_auth(user, pass)` | HTTP Basic authentication guard
`web.body_limit(max_bytes)` | Request body payload size limit guard
`web.rate_limit(max, window)` | Rate limiter guard with sliding window
`web.timeout(ms)` | Request execution timeout guard
`web.compress()` | Gzip / Deflate compression middleware
`web.json(data, [status])` | Helper constructing JSON response dictionary
`web.html(html, [status])` | Helper constructing HTML SSR response dictionary
`web.redirect(url, [status])` | Helper constructing redirect response dictionary

Route Definition & Variadic Guards:
```rudy
import web

app = web.App()
app.use(web.request_id())
app.use(web.cors())

# Built-in JWT guard
jwt_guard = web.jwt_auth("secret_key")

def require_admin(c):
    payload = c.var("jwt_payload")
    if not payload or payload.get("role") != "admin":
        return c.json({"error": "Forbidden"}, 403)

def admin_handler(c):
    return c.json({"status": "ok", "user": c.var("user_id")})

# Variadic route registration: app.get(path, g1, g2, ..., handler)
app.get("/admin/dashboard", jwt_guard, require_admin, admin_handler)
```

Gotcha: Per-route guards execute sequentially before the route handler. Any guard returning an early response dictionary short-circuits execution immediately.

## threading / asyncio / actor

For the full concurrency reference, see the `rudy-concurrency` skill. One-line summary:

- `threading` - OS threads with `Lock`, `Thread(fn, [args])`, `.start()` / `.join()`.
- `asyncio` - coroutines, `create_task(fn, args)`, `asyncio.run(task)`, `asyncio.sleep(s)`.
- `actor` - message-passing isolation: `actor.spawn(handler)`, `actor.send(msg)`, `actor.recv()`, `actor.is_alive()`.

## jit / gpu / tensor

For the full performance and accelerator reference, see the `rudy-perf-engineering` skill. One-line summary:

- `jit` - function-level JIT compilation (`@jit` decorator) for hot loops.
- `gpu` - device query, transfer, kernel launch helpers.
- `tensor` - N-D array with `tensor.from_list`, `+`/`-`/`*`/`/` element-wise, `@` matmul, `.sum()`, `.mean()`, `.max()`, `.min()`, `.transpose()`.

## py / python (CPython Dynamic Polyglot Bridge)

Dynamic host CPython runtime loader and PyPI package interop.

Function | Description
---|---
`py.is_available()` | True if host CPython DLL / shared library is loaded
`py.version()` | CPython version string (e.g. "3.12.3")
`py.import_module(name)` | Import real host Python module (e.g. "numpy", "requests")
`py.eval(code_str)` | Evaluate Python expression string
`py.exec(code_str)` | Execute Python statement string (returns last evaluated expression or fallback string)
`py.call_kw(fn, args, kwargs)` | Call Python function with positional and keyword arguments
`py.dir(obj)` | Reflection: list of attributes and methods as Rudy list
`py.to_tensor(ndarray)` | Convert NumPy array to native Rudy `ObjTensor`
`py.from_tensor(tensor)` | Convert Rudy `ObjTensor` to NumPy `ndarray`
`py.release(handle)` | Explicitly release CPython handle from registry
`py.gc_collect()` | Trigger CPython cyclic garbage collector

```rudy
import py

np = py.import_module("numpy")
arr = np.array([10, 20, 30])
print(arr.sum())        # Direct method invocation -> 60
print(arr[0])           # Direct subscript access -> 10
arr[0] = 999            # In-place subscript assignment
print(len(arr))         # Direct sequence length -> 3

for x in arr:           # Direct for-in iteration
    print(x)
```

## Built-in functions (no import needed)

Always available in every scope.

Function | Description
---|---
`print(*args)` | Write to stdout (default `sep=' '`, `end='\n'`)
`len(x)` | Length of sequence or mapping
`range([start,] stop[, step])` | Integer iterator
`type(x)` | Runtime type string (`"int"`, `"str"`, `"list"`, ...)
`isinstance(x, T)` | Type check — walks inheritance chain
`str(x)` / `int(x)` / `float(x)` / `bool(x)` | Conversions
`list(x)` / `tuple(x)` / `dict(x)` / `set(x)` | Container constructors
`min(*args)` / `max(*args)` / `sum(iter)` | Reductions
`abs(x)` / `round(x)` | Numerics
`open(path, mode='r')` | Open file handle (use `with` for auto-close)
`input(prompt='')` | Read line from stdin
`id(x)` / `hash(x)` / `repr(x)` | Introspection
`globals()` / `locals()` | Scope dicts
`callable(x)` | Is x callable
`hasattr(obj, name)` / `getattr(obj, name, default)` / `setattr(obj, name, value)` / `delattr(obj, name)` | Attribute protocol
`enumerate(iter, start=0)` | `→ [(0,v0), (1,v1), ...]` — use in `for i, v in enumerate(xs):`
`zip(*iters)` | `→ [(a0,b0), (a1,b1), ...]` — transposes iterables
`sorted(xs)` / `sorted(xs, True)` | Sorted copy — second arg `True` for reverse
`reversed(xs)` | Reversed copy (returns new list)
`any(xs)` / `all(xs)` | Short-circuit truthiness reduction on lists
`map(fn, xs)` | Apply fn to each element → new list
`filter(fn, xs)` | Keep elements where fn(x) is truthy → new list

```rudy
nums = [3, 1, 4, 1, 5, 9]
print(sum(nums))
print(min(nums), max(nums))
print(sorted(nums))              # [1, 1, 3, 4, 5, 9]
print(sorted(nums, True))        # [9, 5, 4, 3, 1, 1] (reverse)
nums.sort(reverse=True)          # in-place sort with keyword arg

for i, v in enumerate(nums):
    print(i, v)

doubles = list(map(lambda x: x * 2, [1, 2, 3]))   # [2, 4, 6]
evens   = list(filter(lambda x: x % 2 == 0, nums)) # even subset
```

## uuid

Generate RFC 4122 UUIDs.

```rudy
import uuid
u4 = uuid.uuid4()   # random UUID string, e.g. "550e8400-e29b-41d4-a716-446655440000"
u1 = uuid.uuid1()   # time-based UUID string
print(u4)
```

## shutil

High-level file/directory operations.

Function | Description
---|---
`shutil.copy(src, dst)` | Copy file (content only, no metadata)
`shutil.move(src, dst)` | Move or rename a file/directory
`shutil.rmtree(path)` | Recursively delete a directory tree

```rudy
import shutil
shutil.copy("src.txt", "dst.txt")
shutil.move("old_dir", "new_dir")
shutil.rmtree("tmp_build")
```

## datetime

Date, time, and duration utilities.

Function / Method | Description
---|---
`datetime.now()` | Current local datetime object
`datetime.date(y, m, d)` | Date-only object
`datetime.timedelta(seconds=N)` | Duration object
`dt.isoformat()` | ISO 8601 string (`"2026-09-04T12:34:56"`)
`dt.strftime(fmt)` | Format string (C `strftime` codes)
`td.total_seconds()` | Total seconds in timedelta (float)

```rudy
import datetime
now = datetime.now()
print(now.isoformat())
print(now.strftime("%Y-%m-%d"))

d = datetime.date(2026, 1, 15)
print(d.isoformat())   # "2026-01-15"

td = datetime.timedelta(seconds=3600)
print(td.total_seconds())   # 3600.0
```

## argparse

Command-line option and argument parsing (Python stdlib compatible).

Class / Method | Description
---|---
`argparse.ArgumentParser(description=...)` | Create a new argument parser
`parser.add_argument(name_or_flag, ...)` | Define an option or positional argument
`parser.parse_args([argv])` | Parse command-line args; returns `argparse.Namespace`
`parser.print_help()` | Print formatted CLI help message to stdout
`parser.format_help()` | Return help message string
`parser.error(msg)` | Print error message and exit with status 2
`argparse.Namespace(**kwargs)` | Object container holding parsed argument values

Supported `add_argument()` parameters:
- Option flags: `--long`, `-s`, or positional parameter name (`"filename"`)
- `type`: `str`, `int`, `float`
- `default`: default value when option is not specified
- `action`: `"store_true"` / `"store_false"` for boolean flags
- `choices`: list of permissible values
- `help`: human-readable description displayed in `--help`

```rudy
import argparse

parser = argparse.ArgumentParser(description="Process dataset.")
parser.add_argument("input", help="Path to input file")
parser.add_argument("--epochs", "-e", type=int, default=10, help="Training epochs")
parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logs")

args = parser.parse_args(["data.csv", "-e", "25", "-v"])
print(args.input)      # "data.csv"
print(args.epochs)     # 25
print(args.verbose)    # True
```

Gotcha: `parse_args()` automatically defaults to `sys.argv[1:]` if no argument list is passed explicitly. `Namespace` can be instantiated directly via `Namespace(x=10)` or `Namespace({'x': 10})`.

## Reflection & Introspection Built-ins

Global built-in functions available without import for dynamic inspection and manipulation:

Function | Description
---|---
`getattr(obj, name[, default])` | Get object attribute value; returns default or raises `AttributeError`
`setattr(obj, name, val)` | Set attribute or property on instance/class/module/dict
`hasattr(obj, name)` | Check if attribute exists on object (returns `True` or `False`)
`delattr(obj, name)` | Delete attribute from instance or dict key
`callable(obj)` | Return `True` if object is callable (function, native, class, bound method, instance with `__call__`)
`issubclass(sub, sup)` | Return `True` if `sub` inherits from `sup` (class or tuple/list of classes)
`id(obj)` | Return unique integer memory identity of object
`hash(obj)` | Return integer hash value; raises `TypeError` for unhashable collections (list, dict)
`repr(obj)` | Return canonical string representation (quotes strings, escapes newlines)
`chr(i)` / `ord(c)` | Convert Unicode codepoint to string and character to codepoint integer
`bin(x)` / `oct(x)` / `hex(x)` | Format integer to binary (`0b...`), octal (`0o...`), or hex (`0x...`) string
`divmod(a, b)` | Return pair `[a // b, a % b]` computed together
`pow(b, e[, m])` | Return base^exp or modular exponentiation (base^exp) % mod
`locals()` | Return dictionary of local variables in current call frame
`dir([obj])` | Return sorted list of attributes/methods on object, or global symbols if called without arguments

```rudy
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

p = Point(10, 20)
print(hasattr(p, "x"))            # True
print(getattr(p, "x"))            # 10
setattr(p, "z", 30)
print(getattr(p, "z"))            # 30
print(callable(p.__init__))       # True
print(id(p) > 0)                  # True
print(hex(255))                   # "0xff"
print(pow(2, 10, 1000))           # 24
```

## traceback

Format and inspect runtime exceptions and active call stack traces (v7.105.0).

Function | Description
---|---
`traceback.format_exc()` | Return formatted traceback and exception string of the active exception
`traceback.print_exc()` | Print formatted traceback directly to `sys.stderr`
`traceback.format_stack()` | Return current call stack frames as list of formatted strings
`traceback.print_stack()` | Print current call stack directly to `sys.stderr`
`traceback.extract_tb()` | Return list of structured frame dicts `[{'file', 'line', 'name'}]` for active traceback
`traceback.extract_stack()` | Return list of structured frame dicts `[{'file', 'line', 'name'}]` for current call stack

```rudy
import traceback

def compute(x):
    if x <= 0:
        raise ValueError("x must be positive")
    return 100 / x

try:
    compute(0)
except ValueError:
    tb_str = traceback.format_exc()
    print("Handled error with traceback:")
    print(tb_str)
```

Gotcha: `format_exc()` and `print_exc()` operate on the active exception; call them inside an `except` handler. Outside an active handler they report no active exception.

## unittest

Python-compatible unit testing framework, test assertions, fixtures, and discovery (v7.104.0).

Class / Function | Description
---|---
`unittest.TestCase` | Base class for defining unit test cases
`self.assertEqual(a, b, [msg])` | Assert `a == b`
`self.assertNotEqual(a, b, [msg])` | Assert `a != b`
`self.assertTrue(x, [msg])` | Assert `bool(x) == True`
`self.assertFalse(x, [msg])` | Assert `bool(x) == False`
`self.assertIsNone(x, [msg])` | Assert `x is None`
`self.assertIsNotNone(x, [msg])` | Assert `x is not None`
`self.assertIn(member, container, [msg])` | Assert `member in container`
`self.assertNotIn(member, container, [msg])` | Assert `member not in container`
`self.assertGreater(a, b, [msg])` | Assert `a > b`
`self.assertLess(a, b, [msg])` | Assert `a < b`
`self.assertAlmostEqual(a, b, [places], [msg])` | Assert `round(abs(b - a), places) == 0`
`self.setUp()` | Fixture hook executed before each `test_*` method
`self.tearDown()` | Fixture hook executed after each `test_*` method
`@unittest.skip(reason)` | Decorator to skip a test method or class
`@unittest.skipIf(cond, reason)` | Decorator to skip test conditionally
`unittest.main()` | Run all `TestCase` subclasses and methods discovered in globals

```rudy
import unittest

class CalculationTest(unittest.TestCase):
    def setUp(self):
        self.base = 10

    def test_add(self):
        self.assertEqual(self.base + 5, 15)

    def test_membership(self):
        items = ["alpha", "beta", "gamma"]
        self.assertIn("beta", items)
        self.assertNotIn("delta", items)

    @unittest.skip("pending feature")
    def test_future(self):
        pass

if __name__ == "__main__":
    unittest.main()
```

Gotcha: Test methods must start with `test_`. Can be executed with `rudy test file.rdy` or `rudy -m unittest file.rdy`.

## url

RFC 3986 URL parsing, percent-encoding, query encoding, and resolution (v7.103.0).

Function | Description
---|---
`url.parse(url_str)` | Parse URL into dictionary with `scheme`, `netloc`, `path`, `query`, `fragment`, `hostname`, `port`
`url.urlunparse(dict)` | Reconstruct normalized URL string from component dictionary
`url.quote(s, [safe])` | Percent-encode string; default safe characters `"/"`
`url.unquote(s)` | Decode percent-encoded hexadecimal `%XX` sequences
`url.quote_plus(s, [safe])` | Percent-encode string replacing spaces with `+`
`url.unquote_plus(s)` | Decode percent-encoded string converting `+` back to spaces
`url.encode_query(dict)` | Convert dictionary of key-value pairs into URL query string (`key1=val1&key2=val2`)
`url.decode_query(query_str)` | Parse query string into dictionary of key-value pairs
`url.urljoin(base, rel)` | Resolve relative URL path against base URL

```rudy
import url

parsed = url.parse("https://api.example.com:8080/v1/search?q=rudy+lang#results")
print(parsed["hostname"])   # "api.example.com"
print(parsed["port"])       # 8080
print(parsed["path"])       # "/v1/search"

encoded = url.quote("hello world/test")
print(encoded)              # "hello%20world/test"

query = url.encode_query({"name": "Rudy Programmer", "page": 1})
print(query)                # "name=Rudy%20Programmer&page=1"

joined = url.urljoin("https://example.com/docs/api/", "../guide.html")
print(joined)               # "https://example.com/docs/guide.html"
```

## glob

Cross-platform filesystem pathname pattern expansion (v7.103.0).

Function | Description
---|---
`glob.glob(pattern)` | Return list of matching file paths matching Unix shell-style wildcard pattern (`*`, `?`, `[...]`)

```rudy
import glob

# Match all Rudy source files
scripts = glob.glob("examples/*.rdy")
print(f"Found {len(scripts)} example scripts.")

# Match files in current directory
all_files = glob.glob("*.*")
```

Gotcha: `glob.glob` preserves the directory prefix on all platforms (e.g. `glob.glob("dir/*.ext")` returns `["dir/file1.ext", "dir/file2.ext"]` uniformly across Windows and Linux).

## unittest

Python-compatible test case assertions and runner lifecycle (v7.104.0).

Function / Class | Description
---|---
`unittest.TestCase` | Base test class subclassed by unit test suites
`assertEqual(a, b)` | Assert equality ($a == b$)
`assertNotEqual(a, b)` | Assert inequality ($a \ne b$)
`assertTrue(x)` / `assertFalse(x)` | Assert boolean truthiness
`assertIsNone(x)` / `assertIsNotNone(x)` | Assert None-ness
`assertIn(item, container)` | Assert membership ($item \in container$)
`assertNotIn(item, container)` | Assert non-membership ($item \notin container$)
`assertGreater(a, b)` / `assertLess(a, b)` | Numerical comparison assertions
`assertAlmostEqual(a, b, [places])` | Floating point delta assertion
`@unittest.skip(reason)` | Unconditional test skip decorator
`@unittest.skipIf(condition, reason)` | Conditional test skip decorator
`unittest.main()` | Test discovery and runner entrypoint

```rudy
import unittest

class CalculationTest(unittest.TestCase):
    def setUp(self):
        self.base = 10

    def test_arithmetic(self):
        self.assertEqual(self.base + 5, 15)
        self.assertTrue(self.base > 0)

if __name__ == "__main__":
    unittest.main()
```

## traceback

Call stack formatting and exception traceback inspection (v7.105.0).

Function | Description
---|---
`traceback.format_exc()` | Return formatted traceback string of active exception
`traceback.print_exc()` | Print traceback directly to stderr
`traceback.format_stack()` | Return list of active call stack frame strings
`sys.exc_info()` | Return `(type, value, traceback)` tuple for current exception

```rudy
import traceback
import sys

try:
    1 / 0
except ZeroDivisionError as e:
    tb_str = traceback.format_exc()
    print("Caught error:", e)
    print("Traceback:\n", tb_str)
```

## simd

Vectorized CPU math kernels, neural activations, attention, and quantization (v7.115.0+ / v7.119.0).

Function | Description
---|---
`simd.is_available()` | Probe if SIMD vector subsystem is available
`simd.avx2_available()` | Probe if host CPU supports AVX2 256-bit hardware acceleration
`simd.fma(a, b, c)` | Hardware 256-bit AVX2 Fused Multiply-Add ($a \cdot b + c$)
`simd.sum(v)` / `simd.min(v)` / `simd.max(v)` | Vectorized sum, min, and max reductions
`simd.variance(v, [unbiased])` | Vectorized variance with Bessel's correction option
`simd.std(v, [unbiased])` | Vectorized standard deviation $\sqrt{\text{var}}$
`simd.normalize(v, [eps])` | Vector zero-mean unit-variance normalization
`simd.cumsum(v)` | Vectorized prefix sum / cumulative summation scan
`simd.exp(v)` / `simd.log(v)` | Vectorized natural exponential and logarithm
`simd.sqrt(v)` / `simd.abs(v)` | Vectorized square root and absolute values
`simd.pow(v, exp)` | Vectorized element-wise exponentiation $v^{\text{exp}}$
`simd.clamp(v, min, max)` | Vectorized clamping to $[min, max]$ interval
`simd.add(a, b)` / `simd.sub(a, b)` | Polymorphic element-wise add / sub on tensors or lists
`simd.mul(a, b)` / `simd.div(a, b)` | Polymorphic element-wise mul / div on tensors or lists
`simd.scale(a, scalar)` | Polymorphic scaling by scalar multiplier
`simd.dot(a, b)` | Vectorized dot product $\sum a_i b_i$
`simd.norm(a)` | L2 Euclidean vector norm
`simd.cosine_similarity(a, b)` | Normalized cosine similarity metric
`simd.topk(a, k)` | Top-k maximum values and indices dict
`simd.argmax(a)` / `simd.argmin(a)` | Index of maximum / minimum value
`simd.matmul(A, B)` / `simd.matmul_2d(A, B)` | SIMD accelerated 2D matrix multiplication ($M \times K \times N$)
`simd.transpose(A)` | SIMD accelerated 2D matrix transposition
`simd.rms_norm(x, [eps])` | Root Mean Square Normalization
`simd.layer_norm(x, [eps])` | Layer Normalization
`simd.gelu(x)` / `simd.silu(x)` | Gaussian Error & Sigmoid Linear Unit activations
`simd.relu(x)` / `simd.sigmoid(x)` / `simd.tanh(x)` | Rectified Linear, Sigmoid, & Tanh activations
`simd.rope(x, pos, dim, [theta])` | Rotary Position Embedding
`simd.flash_attention(q, k, v, [scale])` | Memory-efficient single-pass flash attention
`simd.quantize_any_bit(x, bits)` | Symmetric $N$-bit quantization ($1 \le bits \le 8$)
`simd.ternary_gemm(A, B, M, K, N)` | 1.58-bit BitNet ternary matrix multiplication
`simd.bf16_gemm(A, B, M, K, N)` | Bfloat16 matrix multiplication
`simd.cross_entropy(logits, target)` | Cross-entropy loss scalar
`simd.cross_entropy_grad(logits, target)` | Dict of loss and gradient vector
`simd.adam_step(...)` | In-place AdamW parameter update step

```rudy
import simd

a = [1.0, 2.0, 3.0, 4.0]
b = [0.5, 1.5, 2.5, 3.5]
dot = simd.dot(a, b)
norm = simd.norm(a)
silu_res = simd.silu(a)
rms = simd.rms_norm(a)
```
## heapq (v7.197.0+)

Binary min-heap priority queue algorithms in pure ANSI C11. Supports numbers, strings, nested lists/tuples, and user-defined objects implementing `__lt__`.

Function | Description
---|---
`heapq.heappush(heap, item)` | Push item onto heap, maintaining min-heap invariant ($O(\log N)$)
`heapq.heappop(heap)` | Pop and return the smallest item from heap ($O(\log N)$)
`heapq.heapify(list)` | Transform list into a min-heap in-place in linear time ($O(N)$)
`heapq.heappushpop(heap, item)` | Fast combined push followed by pop
`heapq.heapreplace(heap, item)` | Fast pop followed by push
`heapq.nsmallest(n, iterable)` | Return a list with the $n$ smallest elements
`heapq.nlargest(n, iterable)` | Return a list with the $n$ largest elements

```rudy
import heapq

# 1. Basic min-heap operations
h = []
heapq.heappush(h, 30)
heapq.heappush(h, 10)
heapq.heappush(h, 20)
print(heapq.heappop(h))  # 10

# 2. In-place heapify
nums = [50, 10, 40, 20, 30]
heapq.heapify(nums)
print(nums[0])  # 10 (minimum element at index 0)

# 3. Top-N smallest and largest
smallest_2 = heapq.nsmallest(2, nums)  # [10, 20]
largest_2 = heapq.nlargest(2, nums)    # [50, 40]
```

## itertools (v7.197.0+)

High-performance iterator building blocks and combinatoric generators in pure ANSI C11.

Function | Description
---|---
`itertools.count(start=0, step=1)` | Infinite arithmetic progression: $start, start+step, \dots$
`itertools.cycle(iterable)` | Infinite cyclical repetition over elements
`itertools.repeat(object, times=None)` | Repeat an object endlessly or $times$ times
`itertools.chain(*iterables)` | Chain consecutive iterables into a single sequence
`itertools.islice(iterable, [start], stop, [step])` | Slice an iterator by index range
`itertools.accumulate(iterable, func=None)` | Running cumulative sums or binary reductions
`itertools.compress(data, selectors)` | Filter data elements corresponding to truthy selectors
`itertools.filterfalse(predicate, iterable)` | Elements where `predicate(x)` is falsy
`itertools.product(*iterables)` | Cartesian product of input iterables
`itertools.permutations(iterable, r=None)` | All $r$-length permutations of elements
`itertools.combinations(iterable, r)` | $r$-length combinations in sorted order without replacement

```rudy
import itertools

# 1. Infinite and sequence chaining
ch = itertools.chain([1, 2], [3, 4])  # [1, 2, 3, 4]

# 2. Slicing and accumulation
sl = itertools.islice([10, 20, 30, 40], 1, 3)  # [20, 30]
acc = itertools.accumulate([1, 2, 3, 4])       # [1, 3, 6, 10]

# 3. Filtering
truthy = itertools.compress(["a", "b", "c"], [1, 0, 1])  # ["a", "c"]
ff = itertools.filterfalse(lambda x: x > 2, [1, 2, 3, 4]) # [1, 2]

# 4. Combinatorics
prod = itertools.product([1, 2], ["a", "b"])  # [[1, 'a'], [1, 'b'], [2, 'a'], [2, 'b']]
perms = itertools.permutations([1, 2, 3], 2)   # 6 permutations of length 2
combs = itertools.combinations([1, 2, 3], 2)   # [[1, 2], [1, 3], [2, 3]]
```

## openai / openai_server (OpenAI-Compatible Inference Server) (v7.245.0)

Built-in native server module for launching OpenAI-compatible HTTP & SSE streaming inference endpoints:

Function | Description
---|---
`openai.serve(model_path, [port=8000], [host="127.0.0.1"], [model_name=""], [gpu_layers=33], [context_size=4096], [threads=8])` | Starts synchronous OpenAI-compatible HTTP and SSE streaming server.

```rudy
import openai

# Start server serving GGUF model with GPU offloading:
openai.serve(
    model_path = "models/MiniCPM5-2B-Q4_K_M.gguf",
    port = 8000,
    host = "127.0.0.1",
    model_name = "minicpm5-2b",
    gpu_layers = 42,
    context_size = 4096,
    threads = 8
)
```

Both `import openai` and `import openai_server` are available as built-in native modules.

## pathlib (v7.245.0+)

Object-oriented filesystem path operations in pure ANSI C11 with `/` operator path joining and auto-populated properties.

Function / Property | Description
---|---
`pathlib.Path(path)` | Create a Path object representing a filesystem path
`p / "child"` | Join paths using the division operator (`/`)
`p.name` | The final path component (e.g. `"file.txt"`)
`p.stem` | The final path component without suffix (e.g. `"file"`)
`p.suffix` | The file extension with dot (e.g. `".txt"`)
`p.parent` | The logical parent directory as a Path
`p.exists()` | Returns True if the path points to an existing file or directory
`p.is_file()` / `p.is_dir()` | Return True if path is a regular file or directory
`p.read_text()` / `p.write_text(s)` | Read or write entire file contents as string
`p.read_bytes()` / `p.write_bytes(b)` | Read or write entire file contents as bytes/string
`p.unlink()` | Remove/delete this file
`p.mkdir([parents=False, exist_ok=False])` | Create this directory
`p.rmdir()` | Remove this directory (must be empty)
`p.resolve()` / `p.absolute()` | Return absolute resolved Path
`p.as_posix()` / `str(p)` | Forward-slash POSIX representation or system string

```rudy
import pathlib

p = pathlib.Path("data") / "logs" / "app.log"
if not p.parent.exists():
    p.parent.mkdir(parents=True, exist_ok=True)

p.write_text("Initialization complete.\n")
print("File name:", p.name, "Stem:", p.stem, "Suffix:", p.suffix)
print("Content:", p.read_text())
```

## io (v7.245.0+)

In-memory stream and buffer I/O implementations in pure ANSI C11.

Class / Function | Description
---|---
`io.StringIO([initial_value=""])` | Text I/O stream using an in-memory buffer
`io.BytesIO([initial_bytes=""])` | Binary I/O stream using an in-memory byte buffer
`stream.write(s)` | Write string or bytes to stream; returns number of characters written
`stream.read([n=-1])` | Read at most n characters/bytes (or all if omitted/negative)
`stream.readline()` | Read one line up to and including the next newline
`stream.getvalue()` | Return the entire buffer contents without changing stream position
`stream.seek(offset, [whence=0])` | Change stream position (`SEEK_SET=0`, `SEEK_CUR=1`, `SEEK_END=2`)
`stream.tell()` | Return the current stream position integer
`stream.truncate([size])` | Truncate buffer to given size (or current position)
`stream.close()` | Close stream and mark as closed
`stream.flush()` | Flush stream (no-op for memory streams)
`with stream:` | Context manager automatically closing stream on exit

```rudy
import io

buf = io.StringIO()
buf.write("line 1\nline 2\n")
print("Buffer size:", buf.tell())
buf.seek(0)
print("First line:", buf.readline().strip())
print("Full text:", buf.getvalue())
buf.close()
```

## requests (v7.245.0+)

Ergonomic HTTP client for network requests, JSON decoding, and status verification.

Function / Attribute | Description
---|---
`requests.get(url, [headers])` | Perform HTTP GET request returning a Response object
`requests.post(url, [data, headers])` | Perform HTTP POST request
`requests.put` / `delete` / `patch` / `head` | HTTP PUT, DELETE, PATCH, HEAD requests
`requests.request(method, url, [data, headers])` | Custom HTTP request
`requests.codes` | Status code constants (`OK=200`, `CREATED=201`, `NOT_FOUND=404`, etc.)
`response.status_code` | Integer HTTP response status code (e.g. 200, 404)
`response.ok` | Boolean True if `status_code < 400`
`response.text` | Decoded string body of the HTTP response
`response.content` | Raw body data of the HTTP response
`response.headers` | Dictionary of HTTP response headers
`response.json()` | Parse response body directly into a Rudy dict or list
`response.raise_for_status()` | Raise `HTTPError` if `response.ok` is False; caught by `try...except`

```rudy
import requests

resp = requests.get("https://httpbin.org/get")
if resp.ok:
    data = resp.json()
    print("Origin IP:", data["origin"])

# Status error handling
try:
    bad = requests.get("https://httpbin.org/status/404")
    bad.raise_for_status()
except:
    print("Caught 404 Not Found error successfully!")
```

## copy (v7.245.0+)

Shallow and deep object duplication in pure ANSI C11.

Function | Description
---|---
`copy.copy(obj)` | Return a shallow copy of lists, dictionaries, records, or instances
`copy.deepcopy(obj)` | Return a recursive deep copy with recursion depth guard

```rudy
import copy

nested = [1, [2, 3], {"key": "val"}]
shallow = copy.copy(nested)
deep = copy.deepcopy(nested)

nested[1][0] = 999
print(shallow[1][0])  # 999 (shares inner list)
print(deep[1][0])     # 2   (independent duplicate)
```

## contextlib (v7.245.0+)

Utilities for `with`-statement context managers in pure ANSI C11.

Function | Description
---|---
`contextlib.closing(thing)` | Wraps any object with a `.close()` method into a context manager
`contextlib.nullcontext([enter_result=None])` | No-op context manager returning `enter_result`
`contextlib.suppress(*exceptions)` | Suppress specified exceptions occurring inside the `with` block
`contextlib.contextmanager` | Decorator to construct custom context managers

```rudy
import contextlib

class ManagedResource:
    def __init__(self):
        self.active = True
    def close(self):
        self.active = False
        print("Resource closed!")

res = ManagedResource()
with contextlib.closing(res):
    print("Inside with-block: active =", res.active)
print("After with-block: active =", res.active)
```

## subprocess (v7.245.0+)

Execute external system processes and capture output.

Function / Constant | Description
---|---
`subprocess.run(args)` | Execute command and return a `CompletedProcess` object
`subprocess.check_output(args)` | Execute command and return standard output string (raises on non-zero exit)
`subprocess.check_call(args)` | Execute command and verify exit code 0
`subprocess.PIPE` | Special value (-1) indicating standard stream should be captured
`subprocess.DEVNULL` | Special value (-3) redirecting stream to null device
`subprocess.STDOUT` | Special value (-2) redirecting stderr into stdout
`proc.args` / `proc.returncode` | Executed arguments and process returncode
`proc.stdout` / `proc.stderr` | Captured standard output and error strings
`proc.check_returncode()` | Raise exception if `returncode != 0`

```rudy
import subprocess

output = subprocess.check_output(["cmd.exe", "/c", "echo", "Hello from Rudy!"])
print("Process output:", output.strip())
```

## tempfile (v7.245.0+)

Generate temporary files and directories.

Function | Description
---|---
`tempfile.gettempdir()` | Return the system directory for temporary files
`tempfile.mkdtemp([suffix, prefix, dir])` | Create a uniquely-named temporary directory and return its path
`tempfile.mkstemp([suffix, prefix, dir])` | Create a secure temporary file
`tempfile.TemporaryDirectory()` | Context manager that creates and auto-deletes a temporary directory

```rudy
import tempfile
import pathlib

with tempfile.TemporaryDirectory() as temp_dir:
    p = pathlib.Path(temp_dir) / "scratch.txt"
    p.write_text("Ephemeral data")
    print("Temporary file written to:", p)
# Directory and files automatically cleaned up
```

## collections (v7.245.0+)

Specialized container datatypes in pure ANSI C11.

Class / Function | Description
---|---
`collections.namedtuple(typename, field_names)` | Factory for tuple-like records with named fields and O(1) attribute/index access
`collections.Counter([iterable])` | Dict subclass for counting hashable elements
`collections.defaultdict(default_factory)` | Dict calling default factory when key is missing
`collections.OrderedDict()` | Dict subclass remembering insertion order
`collections.deque([iterable])` | Double-ended queue with $O(1)$ appends and pops on both sides

```rudy
import collections

Point = collections.namedtuple("Point", ["x", "y", "z"])
pt = Point(10, 20, 30)
print(pt.x, pt.y, pt.z)  # Attribute access
print(pt[0], pt[1])      # Index subscripting
print("Length:", len(pt))# len(pt) == 3

counter = collections.Counter(["apple", "banana", "apple", "cherry", "banana", "apple"])
print("Apple count:", counter["apple"])
```

## functools (v7.245.0+)

Higher-order functions and operations on callable objects in pure ANSI C11.

Function | Description
---|---
`functools.partial(func, *args)` | Return partial function object freezing initial positional arguments
`functools.wraps(func)` | Decorator preserving function metadata
`functools.lru_cache([maxsize=128])` | Memoizing decorator caching recent function call results
`functools.reduce(func, iterable[, init])` | Apply binary function cumulatively across elements
`functools.total_ordering` | Class decorator auto-generating remaining comparison methods

```rudy
import functools

def multiply(a, b):
    return a * b

double = functools.partial(multiply, 2)
print("Double 21:", double(21))

@functools.lru_cache(maxsize=64)
def fib(n):
    if n < 2: return n
    return fib(n - 1) + fib(n - 2)

print("Fibonacci 30:", fib(30))
```

## statistics (v7.245.0+)

Mathematical statistics and variance calculations in pure ANSI C11.

Function | Description
---|---
`statistics.mean(data)` | Arithmetic mean ("average") of numbers
`statistics.median(data)` | Median (middle value) of numbers (interpolates average if even length)
`statistics.mode(data)` | Most common single value in discrete dataset
`statistics.variance(data)` | Sample variance ($N-1$ denominator)
`statistics.pvariance(data)` | Population variance ($N$ denominator)
`statistics.stdev(data)` | Sample standard deviation
`statistics.pstdev(data)` | Population standard deviation

```rudy
import statistics

data = [2, 4, 4, 4, 5, 5, 7, 9]
print("Mean:", statistics.mean(data))         # 5.0
print("Median:", statistics.median(data))     # 4.5
print("Mode:", statistics.mode(data))         # 4
print("Pop Variance:", statistics.pvariance(data)) # 4.0
print("Pop Stdev:", statistics.pstdev(data))       # 2.0
```

## logging (v7.245.0+)

Flexible event logging system in pure ANSI C11.

Function / Constant | Description
---|---
`logging.getLogger([name])` | Return a Logger instance for designated module
`logging.basicConfig([level=20])` | Configure global logging threshold
`logging.debug(msg)` / `logger.debug` | Log diagnostic message (Level 10)
`logging.info(msg)` / `logger.info` | Log informational confirmation (Level 20)
`logging.warning(msg)` / `logger.warning` | Log warning of unexpected event (Level 30)
`logging.error(msg)` / `logger.error` | Log runtime error (Level 40)
`logging.critical(msg)` / `logger.critical` | Log severe failure (Level 50)
Constants | `DEBUG` (10), `INFO` (20), `WARNING` (30), `ERROR` (40), `CRITICAL` (50)

```rudy
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("auth_service")

logger.info("User login attempt: alice")
logger.warning("Rate limit approaching for client")
```

## Module path resolution

When you write `import x`, Rudy looks up `x` in this order:

1. The current working directory of the script.
2. Every directory listed in the `RUDY_PATH` environment variable (colon-separated, like `PATH`).
3. `./rudy_packages/` in the workspace.
4. The interpreter's bundled `./stdlib/` directory.

Third-party modules are added with the package manager:

```powershell
rudy pkg install <name>
```

Gotcha: relative imports (`from . import x`) are resolved against the importing file's directory - place helper modules next to the entry script, or add the directory to `RUDY_PATH` before running.