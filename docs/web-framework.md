# Rudy Micro-Web Framework (`import web`)

The `web` module provides an ultra-fast, C11-backed HTTP micro-framework and edge routing engine for building REST APIs, SSR web applications, microservices, and **Cloudflare Workers / Serverless Edge** handlers in RudyLang.

---

## 1. Quick Start (Hono & Express Style)

Rudy provides `web.App()` and its alias `web.Hono()` for declarative routing:

```python
import web

# Initialize app instance (web.Hono is an alias to web.App)
app = web.Hono()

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

Similar to Hono on Cloudflare Workers, Rudy's `app.fetch(request)` evaluates incoming requests directly against the middleware pipeline and route table without requiring a socket listener:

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

## 6. Performance & Memory Telemetry

- **Route Dispatch Latency**: Sub-millisecond route dispatch (< 0.05 ms).
- **RAM Footprint**: Under 13.8 MB baseline.
- **Concurrency**: Native compatibility with the 1,000,000 Actor concurrency engine.

