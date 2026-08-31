# RudyLang Standard Library Reference (v7.22.0)

Rudy provides a rich, batteries-included standard library written in pure ANSI C (C11) and dynamic Rudy abstractions.

---

## ?? Module Catalog

| Category | Modules |
|---|---|
| **Mathematics & Statistics** | `math`, `statistics`, `decimal` |
| **Algorithms & Collections** | `itertools`, `collections`, `heapq`, `bisect`, `graphlib` |
| **Data Formats & Serialization** | `json`, `toml`, `yaml`, `msgpack`, `csv`, `base64` |
| **Compression & Archives** | `zlib`, `bz2`, `lzma`, `zipfile`, `tarfile` |
| **System, OS & CLI** | `os`, `sys`, `subprocess`, `platform`, `tempfile`, `pathlib`, `shlex`, `glob`, `fnmatch`, `logging` |
| **Networking & Web** | `socket`, `http`, `socketserver`, `urllib`, `mimetypes`, `cookies` |
| **Concurrency & Parallelism** | `asyncio`, `actor`, `threading` |
| **Type System & Metaprogramming** | `dataclasses`, `typing`, `types`, `ffi` |
| **Cryptography & Security** | `hashlib`, `secrets`, `crypto` |

---

## 1. ?? Combinatorics & Iteration (`import itertools`)

### Functions
* `itertools.permutations(iterable, [r])` — Return successive r-length permutations of elements in the iterable.
* `itertools.combinations(iterable, r)` — Return r-length subsequences of elements from the input iterable.
* `itertools.product(iterA, iterB)` — Cartesian product of input iterables.
* `itertools.accumulate(iterable)` — Return series of accumulated sums.
* `itertools.chain(*iterables)` — Chain multiple iterables together into a single sequence.

### Example
```python
import itertools

# Permutations
perms = itertools.permutations([1, 2, 3])
print(len(perms)) # 6

# Combinations
combs = itertools.combinations([1, 2, 3, 4], 2)
print(len(combs)) # 6

# Cumulative Sums
sums = itertools.accumulate([1, 2, 3, 4, 5])
print(sums) # [1.0, 3.0, 6.0, 10.0, 15.0]
```

---

## 2. ?? High-Performance Collections (`import collections`)

### Classes & Functions
* `collections.Counter(iterable)` — Dict subclass for counting hashable items.
* `collections.defaultdict(default_factory)` — Dict subclass that calls a factory function to supply missing values.
* `collections.OrderedDict()` — Dict subclass that remembers insertion order.

### Example
```python
import collections

words = ["apple", "banana", "apple", "cherry", "banana", "apple"]
counts = collections.Counter(words)

print(counts["apple"])  # 3
print(counts["banana"]) # 2
print(counts["cherry"]) # 1
```

---

## 3. ?? Extended Number Theory (`import math`)

### Functions in v7.22.0
* `math.gcd(a, b)` — Greatest Common Divisor.
* `math.lcm(a, b)` — Least Common Multiple.
* `math.factorial(n)` — Factorial n!.
* `math.comb(n, k)` — Binomial coefficient n C k.
* `math.perm(n, [k])` — Permutation count n P k.
* `math.isclose(a, b)` — Check equality within floating-point tolerance (1e-9).

### Example
```python
import math

print("GCD(48, 18)     :", math.gcd(48, 18))       # 6
print("LCM(12, 15)     :", math.lcm(12, 15))       # 60
print("Factorial(6)    :", math.factorial(6))     # 720
print("Comb(5, 2)      :", math.comb(5, 2))        # 10
print("Perm(5, 2)      :", math.perm(5, 2))        # 20
print("IsClose(0.1+0.2, 0.3):", math.isclose(0.1 + 0.2, 0.3)) # True
```

---

## 4. ? Priority Queue Binary Heap (`import heapq`)

### Functions
* `heapq.heappush(heap, item)` — Push item onto min-heap maintaining heap invariant.
* `heapq.heappop(heap)` — Pop and return smallest item from heap.
* `heapq.heapify(list)` — Transform list into a heap in-place in linear time.

### Example
```python
import heapq

h = []
heapq.heappush(h, 45)
heapq.heappush(h, 12)
heapq.heappush(h, 89)

print(heapq.heappop(h)) # 12
print(heapq.heappop(h)) # 45
```

---

## 5. ?? IP Address & CIDR Subnet Parser (`import ipaddress`)

### Functions
* `ipaddress.ip_network(cidr_string)` — Parse IPv4/IPv6 CIDR subnet.
* `ipaddress.ip_address(ip_string)` — Parse individual IPv4/IPv6 address.

### Example
```python
import ipaddress

net = ipaddress.ip_network("192.168.1.0/24")
print("CIDR       :", net["cidr"])        # 192.168.1.0/24
print("Is Private :", net["is_private"])  # True
print("Capacity   :", net["num_addresses"]) # 256

ip = ipaddress.ip_address("127.0.0.1")
print("Is Loopback:", ip["is_loopback"]) # True
```

---

## 6. ?? High-Ratio Compression (`import bz2`, `import lzma`)

### Functions
* `bz2.compress(data)` / `bz2.decompress(blob)` — Bzip2 compression codec.
* `lzma.compress(data)` / `lzma.decompress(blob)` — LZMA/XZ extreme compression codec.

### Example
```python
import bz2
import lzma

data = "RUDY_HIGH_THROUGHPUT_PAYLOAD"
compressed_bz2 = bz2.compress(data)
original_bz2 = bz2.decompress(compressed_bz2)

compressed_xz = lzma.compress(data)
original_xz = lzma.decompress(compressed_xz)
```

---

## 7. ?? Configuration & Binary Codecs (`import toml`, `import yaml`, `import msgpack`)

### Functions
* `toml.loads(str)` / `toml.dumps(dict)` — TOML configuration parser and serializer.
* `yaml.safe_load(str)` / `yaml.dump(dict)` — YAML document codec.
* `msgpack.packb(val)` / `msgpack.unpackb(bin)` — MessagePack binary serializer.

### Example
```python
import toml
import yaml
import msgpack

# TOML
cfg = toml.loads("version = '7.22.0'")

# YAML
doc = yaml.safe_load("name: rudy\nport: 8080")

# MessagePack
bin_payload = msgpack.packb({"status": "ok"})
```

---

## 8. ?? Shell Lexing & Web Utilities (`import shlex`, `import mimetypes`, `import cookies`)

### Functions
* `shlex.split(command_str)` — Split command line strings into tokens following POSIX shell quoting rules.
* `shlex.quote(str)` — Shell-escape a string.
* `mimetypes.guess_type(path)` — Guess MIME type of a file by extension.
* `cookies.SimpleCookie()` — Create HTTP Cookie dictionary manager.

### Example
```python
import shlex
import mimetypes
import cookies

# Shell splitting
args = shlex.split("rudy run --config 'my config.toml' -v")
# Result: ['rudy', 'run', '--config', 'my config.toml', '-v']

# MIME type
print(mimetypes.guess_type("image.png")) # image/png
print(mimetypes.guess_type("index.html")) # text/html

# HTTP Cookies
cookie = cookies.SimpleCookie()
```

---

## 9. ??? Declarative Record Models & Typing (`import dataclasses`, `import typing`)

### Decorators & Types
* `@dataclasses.dataclass` — Automatic initializer and repr generator for class records.
* `typing.Union` — Union type constructor for gradual typing annotations.

### Example
```python
import dataclasses
import typing

@dataclasses.dataclass
class User:
    def __init__(self, id, name):
        self.id = id
        self.name = name

u = User(1, "Alice")
```
