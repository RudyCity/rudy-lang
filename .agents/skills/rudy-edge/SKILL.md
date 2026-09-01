---
name: rudy-edge
description: Cloudflare Workers, Serverless Edge computing, KV, D1, R2, Vectorize, Workers AI, Queues, Cron, CDN Cache, Geolocation, Streaming SSE, Durable Objects, Hyperdrive, Analytics, Service Bindings, and Browser Rendering in Rudy (RudyLang v7.67.0+). Use when building, deploying, or debugging edge applications, declarative routing, Cloudflare bindings, or edge CLI workflows.
---

# Rudy Serverless Edge & Cloudflare Workers Reference (v7.67.0+)

The `edge` and `web` modules provide a complete, zero-overhead execution environment for Cloudflare Workers and Serverless Edge runtimes.

---

## 1. Declarative Routing & In-Memory Dispatch

```python
import web

app = web.App()

# Route with dynamic parameter
app.get("/api/v1/users/:id", lambda c: c.json({
    "user_id": c.param("id"),
    "role": c.query("role", "guest")
}, 200))

# Sub-millisecond in-memory dispatch
res = app.fetch({
    "method": "GET",
    "url": "/api/v1/users/42?role=admin"
})
print(res["status"]) # 200
```

---

## 2. Visitor Geolocation & Telemetry

```python
def geo_handler(c):
    country = c.geo("country")    # "ID", "SG", "US"
    city = c.geo("city")          # "Jakarta"
    colo = c.colo()               # "CGK", "SIN", "IAD"
    is_bot = c.is_bot()           # False (Clean)
    return c.json({"country": country, "city": city, "colo": colo}, 200)
```

---

## 3. Streaming Responses & Server-Sent Events

```python
# Live AI Token Streaming
app.get("/api/stream", lambda c: c.stream([
    "Token 1: ", "Hello ", "from ", "Rudy ", "Edge!"
]))

# Server-Sent Events (SSE) Live Feed
app.get("/api/sse", lambda c: c.stream_sse([
    {"event": "ping", "data": "heartbeat"},
    {"event": "message", "data": "Order processed"}
]))
```

---

## 4. Serverless Edge Storage & AI

### Cloudflare KV
```python
import edge
kv = edge.KV("SESSION_CACHE")
kv.put("user_101", "Alice Vance", ttl=3600)
user = kv.get("user_101")
```

### Cloudflare D1 Relational SQLite
```python
d1 = edge.D1("PROD_DB")
d1.exec("CREATE TABLE IF NOT EXISTS users (id INT, name TEXT)")
rows = d1.query("SELECT * FROM users WHERE id = ?", [101])
```

### Cloudflare R2 Blob Storage
```python
r2 = edge.R2("ASSETS_BUCKET")
r2.put("avatar.png", binary_blob)
blob = r2.get("avatar.png")
```

### Cloudflare Vectorize
```python
vdb = edge.Vectorize("EMBEDDINGS")
vdb.insert([{"id": "doc1", "values": [0.1, 0.2, 0.3]}])
matches = vdb.query([0.1, 0.2, 0.3], top_k=3)
```

### Cloudflare Workers AI
```python
ai = edge.AI()
result = ai.run("@cf/meta/llama-3-8b-instruct", "Hello from edge!")
```

---

## 5. Enterprise Coordination & Acceleration

### Durable Objects
```python
do_ns = edge.DurableObject("ROOM_STATE")
do_id = do_ns.id_from_name("room_alpha")
stub = do_ns.get(do_id)
res = stub.fetch({"method": "GET", "url": "/state"})
```

### Hyperdrive DB Acceleration
```python
hyperdrive = edge.Hyperdrive("MAIN_POSTGRES")
conn = hyperdrive.connect()
rows = hyperdrive.query("SELECT * FROM users WHERE active = true")
```

### Analytics Engine
```python
analytics = edge.Analytics("API_EVENTS")
analytics.write_data_point({
    "blobs": ["api_v1", "checkout"],
    "doubles": [0.024, 512.0],
    "indexes": ["tenant_01"]
})
```

### Service Bindings & Edge RPC
```python
auth = edge.Service("AUTH_WORKER")
res = auth.rpc("verifyUser", ["user_101", "admin"])
```

### Headless Browser Rendering
```python
browser = edge.Browser()
screenshot = browser.screenshot("https://rudy.dev")
pdf = browser.pdf("https://rudy.dev")
```

---

## 6. Queues, Cron & CDN Cache Control

```python
# Cloudflare Queues
queue = edge.Queue("ORDER_STREAM")
queue.send({"order_id": "ord_99", "amount": 250})

# Serverless Scheduled Cron
@app.scheduled("*/15 * * * *")
def cleanup_cron(event):
    print("Cron executed at:", event["scheduledTime"])

# Multi-Tier CDN Caching
def cached_route(c):
    c.cache({
        "max_age": 300,
        "s_maxage": 86400,
        "stale_while_revalidate": 60,
        "tags": ["catalog", "v1"]
    })
    return c.json({"catalog": "items"})
```

---

## 7. Edge CLI Toolchain

```powershell
# 1. Scaffolding
rudy edge init my_worker

# 2. Build WebAssembly Isolate
rudy edge build

# 3. Local Development Simulator
rudy edge dev --port 8787
```
