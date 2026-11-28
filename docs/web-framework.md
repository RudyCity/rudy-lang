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
(`{"id": "7", "ok": true}`) — not a Python-repr string.

## 7. Performance & Memory Telemetry

Routing is a linear scan over the registered route table with path-pattern
matching; there is no radix tree. Dispatch cost therefore scales with route
count. No latency, throughput or RSS number is published here — measure your
own workload with `rudy bench <script>` rather than relying on a headline
figure.

The server uses a fixed worker thread pool (`http_thread_pool.c`) with reusable
per-connection contexts, so steady-state request handling does not allocate a
thread per connection.

