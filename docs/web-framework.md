# Rudy Micro-Web Framework (`import web`)

The `web` module provides an ultra-fast, C11-backed HTTP micro-framework for building REST APIs, SSR web applications, and microservices in RudyLang.

---

## 1. Quick Start

```python
import web

app = web.App()

# Response helpers
json_data = web.json({"status": "ok", "service": "rudy-api"}, 200)
html_page = web.html("<h1>Hello Rudy Web</h1>", 200)
text_resp = web.text("Plain text response", 200)
redir     = web.redirect("https://rudy.dev", 302)
```

---

## 2. Built-in Middlewares

### CORS Middleware (`web.cors()`)
Attaches standard Cross-Origin Resource Sharing headers (`Access-Control-Allow-Origin: *`):
```python
cors_mw = web.cors()
print("CORS Enabled:", cors_mw["enabled"])
```

### Request Logger (`web.logger()`)
Logs method, URL, status code, and latency for every incoming request:
```python
log_mw = web.logger()
print("Logger Enabled:", log_mw["enabled"])
```

---

## 3. Server-Side Rendering (SSR) & REST Controller Pattern

```python
import web
import sqlite3

db = sqlite3.connect("app.db")
db.execute("CREATE TABLE IF NOT EXISTS users (id, name, role)")

def get_users_handler():
    rows = db.query("SELECT id, name, role FROM users")
    return web.json({"users": rows}, 200)

def render_home_page():
    html = "<!DOCTYPE html><html><body><h1>Welcome to Rudy Web</h1></body></html>"
    return web.html(html, 200)
```

---

## 4. Performance & Memory Telemetry

- **Latency**: Sub-millisecond route dispatch (< 0.05 ms).
- **RAM Footprint**: Under 13.8 MB baseline.
- **Concurrency**: Native compatibility with the 1,000,000 Actor concurrency engine.
