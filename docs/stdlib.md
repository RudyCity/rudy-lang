# RudyLang Standard Library Reference

Rudy provides a comprehensive, batteries-included standard library written in pure ANSI C (C11) and high-level dynamic abstractions.

---

## 📚 Master Module Catalog

| Category | Modules | Key Functionalities |
|---|---|---|
| **Mathematics & Statistics** | `math`, `statistics`, `decimal`, `simd` | Trigonometry, combinatorics, GCD/LCM, floating-point precision, AVX2 SIMD |
| **Algorithms & Collections** | `itertools`, `collections`, `heapq`, `bisect`, `graphlib`, `queue` | Permutations, Counter, defaultdict, Min-Heap, binary search, DAG sorting |
| **Data Formats & Serialization** | `json`, `toml`, `yaml`, `msgpack`, `csv`, `base64` | Serialization, structured configuration parsing, binary packing |
| **Compression & Archives** | `zlib`, `bz2`, `lzma`, `zipfile`, `tarfile` | DEFLATE, Bzip2, LZMA/XZ compression, ZIP and TAR archives |
| **System, OS & CLI** | `os`, `sys`, `psutil`, `subprocess`, `platform`, `tempfile`, `pathlib`, `shlex`, `glob`, `fnmatch`, `logging` | Telemetry, process execution, filesystem navigation, globbing, logging |
| **Networking, Web & Cloud** | `socket`, `http`, `websocket`, `server`, `web`, `edge`, `url`, `mimetypes`, `cookies` | TCP/UDP sockets, HTTP client, Declarative Web, Cloudflare Edge (KV, D1, R2, Vectorize, AI, Queues, Cron, CDN Cache, Durable Objects) |
| **Concurrency & Parallelism** | `asyncio`, `actor`, `threading` | Coroutines/event loops, lock-free actor message passing, OS threads & GIL |
| **AI, Tensors & GPU** | `torch`, `autograd`, `nn`, `optim`, `gguf`, `tensor`, `gpu`, `webgpu`, `safetensors`, `plot` | PyTorch tensors, autograd DAG, neural layers, GGUF LLM inference, WebGPU compute through the vendored wgpu-native runtime (simulated fallback) |
| **Databases & Storage** | `sqlite3`, `orm`, `postgres`, `mysql`, `mongodb`, `redis`, `kv` | Native SQLite3 loaded at runtime (`winsqlite3.dll` / `libsqlite3`) with bound parameters, persistence and full SQL; ORM CRUD, parameterized QueryBuilder and persistent migrations. `postgres` (v3 simple query; trust/cleartext/md5/**SCRAM-SHA-256** auth), `mysql` (protocol 41; native/caching_sha2 fast auth), `mongodb` (OP_MSG + BSON CRUD; **SCRAM-SHA-256** auth), `cassandra` (CQL native v4; SASL PLAIN auth), `neo4j` (Bolt v4.4) and `redis` (RESP2; optional AUTH) open real TCP connections and fall back to an in-memory simulation (flagged `simulated: True` with `connect_error`) when no server is reachable. Embedded Key-Value store |
| **Cryptography & Security** | `hashlib`, `crypto`, `jwt`, `secrets` | SHA-256/512, HMAC, JSON Web Tokens, UUIDv4, cryptographically secure RNG |
| **Polyglot & Cross-Platform** | `js`, `quickjs`, `v8`, `bun`, `wasm`, `flutter`, `mobile`, `ffi` | JavaScript/JSX runtime, QuickJS sandbox, WASM engine, Flutter channels |
| **Type System & Metaprogramming** | `dataclasses`, `typing`, `types`, `dataframe`, `records` | Data classes, type annotations, columnar DataFrames, compact records |

---

## 1. 🧮 Mathematics & Statistics

### `import math`
```python
import math
print("GCD(48, 18)  :", math.gcd(48, 18))       # 6
print("LCM(12, 15)  :", math.lcm(12, 15))       # 60
print("Factorial(6) :", math.factorial(6))     # 720
print("Comb(5, 2)   :", math.comb(5, 2))        # 10
print("Perm(5, 2)   :", math.perm(5, 2))        # 20
```

For two native integer arguments whose mathematical least common multiple fits
the native signed integer range, strict Python mode (`--python` / `.py`)
returns the nonnegative `math.lcm(a, b)` value, including opposite-sign
pairs, consistent with the Python
[math.lcm](https://docs.python.org/3.12/library/math.html#math.lcm)
numeric contract. Default Rudy retains its historical signed result for
opposite-sign pairs. Zero and same-sign behavior, and `math.gcd`, are
unchanged. This is scoped two-native-integer compatibility; other argument
categories, out-of-range results, and variadic/arbitrary-precision semantics
are not covered by this change.

### `import statistics`
```python
import statistics
data = [10.0, 20.0, 30.0, 40.0, 50.0]
print("Mean    :", statistics.mean(data))     # 30.0
print("Median  :", statistics.median(data))   # 30.0
print("Variance:", statistics.variance(data)) # 250.0
```

In default Rudy mode, `statistics.median` retains its floating-point return
convention. In strict Python (`--python` / `.py`), an odd-length list containing
only native integer values returns its middle integer without conversion to
float. Other input categories retain their existing behavior; this is partial
M7 compatibility, not full `statistics` conformance.


### `import calendar`

For valid native-integer civil dates in years 1–9999, strict Python mode
(`--python` / `.py`) computes Gregorian weekdays without local time
conversion: Monday is 0 and Sunday is 6, as in the Python
[calendar.weekday](https://docs.python.org/3/library/calendar.html#calendar.weekday)
numeric contract (Rudy returns its native int; Python's Day IntEnum surface is not implemented by this change). Default Rudy retains its existing Sunday=0 through Saturday=6
convention. Out-of-scope date/input categories retain their historical
behavior; this is a scoped compatibility improvement, not a complete
Python calendar implementation.

### `import simd`
```python
import simd
a = [1.0, 2.0, 3.0, 4.0]
b = [5.0, 6.0, 7.0, 8.0]
print("SIMD Dot Product:", simd.dot(a, b)) # 70.0
```

---

## 2. 🗂️ Algorithms & Collections

### `import itertools`
```python
import itertools
print("Permutations:", itertools.permutations([1, 2, 3]))
print("Combinations:", itertools.combinations([1, 2, 3, 4], 2))
print("Product     :", itertools.product([1, 2], ["a", "b"]))
print("Accumulate  :", itertools.accumulate([1, 2, 3, 4])) # [1, 3, 6, 10]
```

### `import collections`
```python
import collections
counts = collections.Counter(["apple", "banana", "apple", "cherry", "apple"])
print("Apple count:", counts["apple"]) # 3

d = collections.defaultdict(list)
d["fruits"].append("mango")
print("DefaultDict:", d["fruits"])
```

### `import bisect`

For a sorted native numeric list, the two-argument strict Python
`bisect.bisect(a, x)` alias returns the insertion position after any equal
values, as in the Python
[bisect](https://docs.python.org/3/library/bisect.html#bisect.bisect) numeric
contract. Integer/integer comparisons are exact; finite floats and mixed
integer/float comparisons within the exactly representable integer range
are supported. The default Rudy alias retains its existing left insertion
semantics. Explicit `bisect_left` and `insort` retain their existing
behavior in both modes. Other sequence/value categories, a separate
`bisect_right` API, extra bounds/key arguments, and full Python module
parity are outside this scoped improvement.

### `import heapq`
```python
import heapq
heap = []
heapq.heappush(heap, 42)
heapq.heappush(heap, 10)
heapq.heappush(heap, 25)
print("Smallest:", heapq.heappop(heap)) # 10
```

---

## 3. 📄 Serialization & Data Formats

### `import toml` & `import yaml`
```python
import toml
import yaml

# TOML Parsing
config = toml.loads("""
[server]
port = 8080
host = "127.0.0.1"
""")
print("Server Port:", config['server']['port'])

# YAML Parsing
data = yaml.safe_load("name: RudyLang\nversion: 7.32.0")
print("YAML Name:", data['name'])
```

### `import json` & `import msgpack`
```python
import json
import msgpack

payload = {'status': 'ok', 'code': 200}
json_str = json.dumps(payload)
packed_bytes = msgpack.packb(payload)
```

---

## 4. 🗜️ Compression & Archives

### `import zlib`, `import bz2`, `import lzma`
```python
import zlib
import bz2
import lzma

raw_data = "RudyLang high-performance ANSI C runtime engine" * 10

# Compress & Decompress
compressed_zlib = zlib.compress(raw_data)
print("Zlib Size Ratio:", len(compressed_zlib) / len(raw_data))

compressed_bz2 = bz2.compress(raw_data)
compressed_lzma = lzma.compress(raw_data)
```

---

## 5. 🔐 Cryptography & Security

### `import crypto` & `import jwt`
```python
import crypto
import jwt

# UUIDv4 & Random Cryptographic Bytes
uuid = crypto.uuid4()
print("Generated UUIDv4:", uuid)

# HMAC-SHA256
signature = crypto.hmac_sha256(key="secret_key", message="payload_data")
print("HMAC Signature:", signature)

# JSON Web Tokens (JWT)
token = jwt.encode({'user_id': 42, 'role': 'admin'}, secret="super_secret")
print("JWT Token:", token)

decoded = jwt.decode(token, secret="super_secret")
print("Decoded User ID:", decoded['user_id'])
```

---

## 6. 🌐 Networking & Web Servers

### `import server` (Micro-Web Server)
```python
import server

app = server.App()

@app.route("/api/status")
def status_handler(req):
    return {'status': 'healthy', 'version': '7.32.0'}

# app.listen(port=3000)
```

### `import http` & `import url`
```python
import http
import url

# URL Parsing & Manipulation (RFC 3986)
u = url.parse("https://api.rudylang.dev:8443/v1/users?role=admin&active=true#section")
print("Host:", u["host"], "Path:", u["path"], "Role:", u["params"]["role"])

# URL Encoding, Joining & Unparsing
q = url.quote("hello world & search/1")
print("Quoted URL:", q)
joined = url.urljoin("https://api.rudylang.dev/v1/users", "create")
print("Joined URL:", joined)

# Enterprise HTTP/HTTPS Client (WinHTTP / TLS)
resp = http.get("https://example.com/", {"User-Agent": "RudyLang/7.103.0"})
print("HTTP Status:", resp["status"], "OK:", resp["ok"])
print("Response Headers:", resp["headers"])
```

---

## 7. 💻 System & Filesystem Utilities

### `import pathlib` & `import glob`
```python
import pathlib
import glob

# Path manipulation
p = pathlib.Path("./src/builtin.c")
print("File exists:", p.exists())
print("File name  :", p.name)

# Cross-platform Wildcard Globbing with Prefix Preservation
c_files = glob.glob("src/*.c")
print("Total C Source Files:", len(c_files))
print("First match:", c_files[0]) # 'src/...' prefix is preserved

# Recursive globbing & escaping
all_rdy = glob.glob("examples/**/*.rdy", recursive=True)
escaped = glob.escape("file*.rdy")
```

---

## 🔗 See Also

* [`torch.md`](torch.md) — PyTorch Tensor operations and device management.
* [`autograd.md`](autograd.md) — Reverse-mode automatic differentiation DAG.
* [`nn.md`](nn.md) — Neural network architectures and optimizers.
* [`gguf.md`](gguf.md) — GGUF on-device Large Language Model inference.
* [`orm.md`](orm.md) — Active-Record ORM and SQL QueryBuilder.
* [`psutil.md`](psutil.md) — Real-time process and hardware telemetry.
* [`cloudflare-workers.md`](cloudflare-workers.md) — Cloudflare Workers & Serverless Edge architecture and storage suite.
