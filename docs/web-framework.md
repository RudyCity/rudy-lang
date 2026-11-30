# Rudy Micro-Web Framework (`import web`)

The `web` module provides an ultra-fast, C11-backed HTTP micro-framework and edge routing engine for building REST APIs, SSR web applications, microservices, and **Cloudflare Workers / Serverless Edge** handlers in RudyLang.

---

## 1. Quick Start (Declarative Web Routing)

Rudy provides `web.App()` for declarative routing and middleware management:

```python
import web

# Initialize app instance
app = web.App()

# Global middlewares
app.use(web.cors())
app.use(web.logger())

# Declarative REST routes with Context (c)
def get_user(c):
    user_id = c.param("id")
    role = c.query("role")
    if not role:
        role = "user"
    return c.json({
        "status": "success",
        "user_id": user_id,
        "role": role
    }, 200)

def create_product(c):
    data = c["req"]["body"]
    c.set("X-Service", "RudyEdge/1.0")
    return c.json({"status": "created", "item": data}, 201)

app.get("/api/users/:id", get_user)
app.post("/api/products", create_product)
app.get("/health", lambda c: c.text("OK", 200))
```

---

## 2. Cloudflare Workers & Serverless Edge Dispatch (`app.fetch`)

For Cloudflare Workers and serverless environments, Rudy's `app.fetch(request)` evaluates incoming requests directly against the middleware pipeline and route table without requiring a socket listener:

```python
# Dispatching standard request dict (Cloudflare Worker event)
response = app.fetch({
    "method": "GET",
    "url": "/api/users/42?role=admin",
    "headers": {"Authorization": "Bearer token123"}
})

print(response["status"])                        # 200
print(response["data"]["user_id"])               # 42
print(response["Access-Control-Allow-Origin"])   # * (auto-injected by web.cors)

# Shorthand invocation for URL paths:
health = app.fetch("/health")
print(health["status"])  # 200
print(health["body"])    # "OK"
```

---

## 3. Context (`c`) Object Reference

The context object `c` passed into route handlers and middleware provides:

| Method / Property | Description |
|---|---|
| `c.param(name)` | Retrieves dynamic route path parameter (e.g. `:id`). |
| `c.query(name)` | Retrieves parsed URL query parameter (e.g. `?role=admin`). |
| `c.header(name)` | Retrieves incoming HTTP header value. |
| `c.json(data, status=200)` | Formats and returns a JSON response dict. |
| `c.text(str, status=200)` | Formats and returns a plain text response dict. |
| `c.html(str, status=200)` | Formats and returns an HTML response dict. |
| `c.redirect(url, status=302)` | Returns a redirect response dict. |
| `c.status(code)` | Sets default HTTP status code on Context. |
| `c.set(headerKey, headerVal)` | Attaches a custom response header. |
| `c["req"]` | Dictionary containing `method`, `url`, `path`, `query`, `params`, `headers`, `body`. |

---

## 4. Built-in Middlewares

### CORS Middleware (`web.cors()`)
Attaches standard Cross-Origin Resource Sharing headers (`Access-Control-Allow-Origin: *`):
```python
cors_mw = web.cors()
app.use(cors_mw)
```

### Request Logger (`web.logger()`)
Logs method, URL, status code, and latency for incoming requests:
```python
log_mw = web.logger()
app.use(log_mw)
```

---

## 5. Server-Side Rendering (SSR) & SQLite Integration

```python
import web
import sqlite3

db = sqlite3.connect("app.db")
db.execute("CREATE TABLE IF NOT EXISTS users (id, name, role)")

def get_users_handler(c):
    rows = db.query("SELECT id, name, role FROM users")
    return c.json({"users": rows}, 200)

app.get("/users", get_users_handler)
```

---

## 6. Serving over HTTP

`app.fetch()` is the in-process router. To accept real sockets, call
`app.listen(port)` (aliases `serve`, `start`):

```python
import web
import time

app = web.App()
app.use(web.cors())
app.get("/health", lambda c: c.text("OK", 200))
app.get("/api/users/:id", lambda c: c.json({"id": c.param("id")}, 200))

app.listen(18099)          # spawns the worker-pool server thread, returns
print(app.is_listening())  # True

time.sleep(60)             # keep the script (and thus the process) alive
app.stop()                 # optional: closes the listener
```

> **Keep the script alive.** `listen()` starts a background thread and
> returns; when the script ends the VM shuts down and the process exits, so a
> lone `app.listen(8080)` at the end of a script serves nothing. Block on a
> sleep loop, a blocking call, or your own event loop instead.

Responses are written with the headers you set plus the framework defaults
(`Server`, security headers, CORS). `c.json()` serializes the payload with the
JSON encoder, so the wire body is valid JSON
(`{"id": "7", "ok": true}`) â€” not a Python-repr string.

## 7. Performance & Memory Telemetry

Routing is a linear scan over the registered route table with path-pattern
matching; there is no radix tree. Dispatch cost therefore scales with route
count. No latency, throughput or RSS number is published here â€” measure your
own workload with `rudy bench <script>` rather than relying on a headline
figure.

The server uses a fixed worker thread pool (`http_thread_pool.c`) with reusable
per-connection contexts, so steady-state request handling does not allocate a
thread per connection.

## 8. Server-side Sessions (`web.session`)

`web.session()` installs a stateful session layer. The cookie carries a random
128-bit id plus an HMAC-SHA-256 signature; the data itself never leaves the
server. Sessions are created lazily: the cookie is only issued once a handler
touches `c.session()`.

```python
import web

app = web.App()
app.use(web.session({'secret': 'change-me', 'ttl': 3600, 'cookie': 'sid'}))

def login(c):
    c.session_regenerate()          # rotate id after a privilege change
    c.session('user', 'alice')
    return c.json({'ok': True})

def me(c):
    return c.json({'user': c.session('user')})   # None when absent/forged

def logout(c):
    c.session_destroy()
    return c.json({'bye': True})

app.get('/login', login)
app.get('/me', me)
app.get('/logout', logout)
```

Options: `secret` (HMAC key; a per-process random key is used when omitted),
`ttl` (seconds, default 3600), `cookie` (name, default `rudy_session`),
`secure` (adds `Secure`), `same_site` (default `Lax`).

- `c.session()` returns the session dict, `c.session(key)` reads a value and
  `c.session(key, value)` writes one.
- `c.session_id()` returns the current session id (useful for logging and for
  keying per-session state), or `None` when no session exists yet.
- `c.session_regenerate()` drops the old entry and issues a fresh empty session
  (use it on login to defeat session fixation).
- `c.session_destroy()` deletes the server entry and expires the cookie
  (`Max-Age=0`).
- Expiration slides: once less than half of `ttl` remains, the server-side
  deadline is refreshed on the next access, so an active client keeps its
  session while an idle one expires.
- A cookie with a bad signature, an unknown id or an expired entry is ignored;
  handlers see an empty session, never a forged one.
- The store is in-process (bounded at 8192 live sessions). It does not survive
  a restart; use a database table if you need persistence.

## 9. Rate Limiting (`web.rate_limit`)

Fixed-window, per-client-address limiter. The peer address is used â€” a
spoofable `X-Forwarded-For` header is ignored unless `web.ip_filter` is
explicitly configured with `trust_proxy`.

```python
app.use(web.rate_limit({'limit': 100, 'window': 60}))
# or positional: web.rate_limit(100, 60)
```

Every response carries `X-RateLimit-Limit`, `X-RateLimit-Remaining` and
`X-RateLimit-Reset` (epoch seconds). Requests over the limit get `429` with a
`Retry-After` header and `{"error":"Too Many Requests"}`. Each middleware
instance owns its own counters, so two limiters on one app do not collide.

## 10. Multipart Uploads (`c.form`, `c.file`, `c.save_file`, `c.multipart`)

`multipart/form-data` bodies are parsed lazily on first access. Text fields and
files are exposed separately:

```python
def upload(c):
    title = c.form('title')          # text field
    avatar = c.file('avatar')        # {'filename','content_type','size','content'}
    if avatar is None:
        return c.json({'error': 'avatar required'}, 400)
    c.save_file('avatar', 'uploads/avatar.bin')
    return c.json({'title': title, 'name': avatar['filename'], 'size': avatar['size']})

app.post('/upload', upload)
```

- `c.form()` with no argument returns every text field; `c.form(name)` reads one.
- `c.file(name)` returns the uploaded file record or `None`.
- `c.save_file(name, path)` writes the uploaded bytes to disk and returns a bool.
- `c.multipart()` returns `{'form': {...}, 'files': {...}}` in one call.
- The same lazy parser still handles `application/x-www-form-urlencoded` and
  `application/json` bodies (JSON stays available through `c['req']['body']`).

Limits: 64 MiB per body, 512 parts per request; bodies larger than that are
truncated at the cap rather than trusted.

## 11. Compression, Caching, Ranges & WebSocket (transport layer)

These are properties of the HTTP server (`app.listen()`), not of the handler, so
the in-process `app.fetch()` router keeps returning logical, uncompressed
responses.

**Compression.** Add `app.use(web.compress())` once. A response is
gzip-compressed only when the request's `Accept-Encoding` includes `gzip`;
otherwise the `Content-Encoding` header is removed and the plain body is sent, so
a client is never told to decode bytes that are not gzip. Compressed responses
carry `Vary: Accept-Encoding`. Bodies under 64 bytes, above 8 MiB, already gzip
or incompressible stay plain. The encoder is a self-contained fixed-Huffman
DEFLATE + gzip (CRC32, ISIZE) implementation â€” no zlib dependency.

**Static assets & conditional requests.** Files served from the configured asset
roots (`dist/`, `public/`, `frontend/dist/`,
`examples/fullstack_react_vite/frontend/dist/`) get a strong ETag
(`"<size>-<mtime>"`), `Cache-Control: public, max-age=3600`,
`Accept-Ranges: bytes`, `If-None-Match` â†’ `304 Not Modified`, and single-range
`Range: bytes=start-end` / `bytes=start-` / `bytes=-suffix` â†’ `206 Partial
Content` with `Content-Range`, or `416` when unsatisfiable. Multi-range requests
and `If-Range` are not implemented.

**SPA fallback.** A `web.App` that does not own a path answers 404 and the server
then tries the static roots, finally `index.html`, for `GET`/`HEAD` only.
`POST`/`PUT`/`DELETE` keep the app's own 404 body, so API semantics are not
swallowed by the SPA fallback.

**WebSocket routing.** `app.ws(pattern, handler)` registers a WebSocket route.
The path pattern uses the same matcher as `app.get()` (`:id` params and `*`
wildcards), and WS routes live in their own table so the same pattern can also
answer plain HTTP requests:

```python
def chat(c):
    room = c.param("room")                  # from /chat/:room
    token = c.query("token")                # from ?token=...
    c.send("hello " + c.text())             # text frame; c.text() is the payload

def on_binary(c):
    c.send_binary(c.binary())               # c.binary() is None for text frames

app.ws("/chat/:room", chat)
app.ws("/bin", on_binary)
app.ws("/bye", lambda c: c.close(1000, "done"))
app.ws(any_handler)                         # one-arg form == app.ws("/*", ...)
```

A handler runs once per inbound message with a fresh `WebContext`:
`c.text()` / `c.message()` / `c.payload()` return the message (binary-safe),
`c.binary()` returns it only for binary frames, `c.opcode()` is `1` (text) or
`2` (binary), `c.is_open()` reflects `c.close()`, `c.send()` / `c.send_binary()`
write frames, and `c.close(code, reason)` sends a close frame and ends the
session. The usual context helpers (`c.path()`, `c.query(name)`, `c.param(name)`,
`c.header(name)`, `c['req']`) work unchanged. Returning a string from the
handler is shorthand for one `c.send()`.

Handshake details: `Sec-WebSocket-Accept` = base64(SHA-1(key + GUID)); client
frames must be masked; control frames are handled (ping becomes pong, a client
close is acknowledged with 1000). The frame size cap is 8 KiB; oversized
messages close with `1009`, unmasked/fragmented frames with `1002`, unknown
paths with `1008`, and a handler that raises with `1011`. Sessions end after
120 s of idle, 10 000 messages or 3600 s, and a session notices `app.stop()` at
its next frame (or when the idle read returns) and closes with `1001`.

*Fallback:* an app with **no** `app.ws()` routes keeps the earlier
protocol-level echo (frame opcodes mirrored, nothing else). Raw non-WebApp
routers keep it too, so existing programs do not change behaviour.

*Concurrency contract:* a WebSocket connection occupies one worker thread for
its whole lifetime (the pool is `min(max(2 * CPUs, 8), 64)` threads), and each
handler call runs under the same VM lock as HTTP dispatch. Keep handlers short:
a handler that blocks stalls every other HTTP request, and a long-lived session
removes one worker from the pool. A handler's WS context is per message; do not
stash it in a global and use it later.

Limitations: no permessage-deflate, no fragmented client frames, no
`Sec-WebSocket-Protocol` negotiation, and no Origin allowlist (validate the
`Origin` header in the handler if you need one). A client must wait for the
`101` response before its first frame (RFC 6455 does require this; a frame sent
in the same packet as the upgrade request is discarded).


> The gzip inflater accepts stored and fixed-Huffman streams (what this encoder
> emits); dynamic-Huffman request bodies are not decoded, and request-body
> compression is not supported.
