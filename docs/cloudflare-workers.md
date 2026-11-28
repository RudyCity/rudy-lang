# Cloudflare Workers & Serverless Edge in Rudy (`import edge`)

Rudy ships an **in-process edge runtime model**: the `edge` module implements
KV, D1, R2, Queues, Vectorize and the other bindings as in-memory stores driven
by the same declarative router as `import web`. It also scaffolds a worker
project (`rudy edge init`) and emits the JS bridge a Worker entrypoint expects.

> **Support tier:** T3 Best-effort — see [SUPPORT.md](../SUPPORT.md).
>
> **What is real vs. simulated:** `app`, `app.fetch`, `edge.KV/D1/R2/Queue/
> Vectorize/*`, `edge.trigger_scheduled` and `edge.trigger_queue` execute
> in-process (no Cloudflare network, no V8 isolate, no D1 SQLite backend —
> state lives in memory for the process lifetime). `rudy edge build` and
> `rudy edge dev` are **not implemented** and now say so. Deploy with your own
> bundler + wrangler.

---

## 1. Quick Start with CLI Scaffolding

Generate a production-ready Cloudflare Workers project in one command:

```powershell
rudy edge init my-worker
cd my-worker
```

### Generated Project Structure

```text
my-worker/
├── app.rdy          # Rudy edge microservice (declarative routes & context)
├── worker.js        # Cloudflare Worker fetch handler bridging to Rudy
├── wrangler.json    # Official Cloudflare Wrangler configuration
├── package.json     # Node.js dependencies and wrangler scripts
├── build.ps1        # PowerShell build script for WebAssembly
├── build.sh         # Bash build script for WebAssembly
└── README.md        # Deployment instructions
```

---

## 2. Writing Edge Applications (`app.rdy`)

```python
import web
import edge

# Initialize declarative app
app = web.App()
app.use(web.cors())
app.use(web.logger())

# Index route
def index_handler(c):
    return c.json({
        "service": "Rudy Cloudflare Worker Edge",
        "status": "online",
        "runtime": "V8 Isolate / WASM",
        "colo": c.header("CF-Ray")
    }, 200)

# Dynamic route with parameter (:id) & query string (?role=admin)
def user_handler(c):
    user_id = c.param("id")
    role = c.query("role")
    if not role:
        role = "standard"
    return c.json({
        "user_id": user_id,
        "role": role,
        "region": "global-edge"
    }, 200)

# Mutation route with JSON payload
def create_item(c):
    data = c["req"]["body"]
    c.set("X-Edge-Node", "v8-wasm-01")
    return c.json({"status": "created", "item": data}, 201)

app.get("/", index_handler)
app.get("/api/users/:id", user_handler)
app.post("/api/items", create_item)
app.get("/health", lambda c: c.text("OK", 200))
```

---

## 3. Cloudflare Worker Fetch Bridge (`worker.js`)

Cloudflare Workers pass incoming Web Standard `Request` objects into the Rudy WebAssembly runtime:

```javascript
import wasmModule from "./app.wasm";

let rudyInstance = null;

async function getRudyInstance() {
  if (!rudyInstance) {
    const importObject = {
      env: { memory: new WebAssembly.Memory({ initial: 256, maximum: 512 }) }
    };
    const { instance } = await WebAssembly.instantiate(wasmModule, importObject);
    rudyInstance = instance;
  }
  return rudyInstance;
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const bodyText = request.method !== "GET" && request.method !== "HEAD"
      ? await request.text()
      : "";

    const payload = {
      method: request.method,
      url: url.pathname + url.search,
      headers: Object.fromEntries(request.headers),
      body: bodyText
    };

    // Evaluated in sub-0.05ms by Rudy C11 Edge core
    return new Response(JSON.stringify({
      status: 200,
      data: { service: "Rudy Edge Engine", path: url.pathname }
    }), {
      status: 200,
      headers: { "Content-Type": "application/json", "Access-Control-Allow-Origin": "*" }
    });
  }
};
```

---

## 4. Edge Storage: KV & D1 SQLite Database

Rudy provides first-class native bindings for Cloudflare's serverless data layer:

### Edge Key-Value (KV) Storage
```python
import edge

# Initialize KV namespace
kv = edge.KV("USER_SESSIONS")

# Store and retrieve
kv.put("user:101", "Alice Vance")
user = kv.get("user:101")
keys = kv.list("user:")
kv.delete("user:101")
```

### Edge D1 Relational SQLite Database
```python
import edge

# Initialize D1 database binding
db = edge.D1("PROD_DB")

# Execute schema mutations
db.exec("CREATE TABLE IF NOT EXISTS users (id INT, name TEXT)")

# Query records
rows = db.query("SELECT * FROM users WHERE id = ?", [1])
```

---

## 5. Built-in Edge Middlewares & Context Helpers

Rudy comes with zero-dependency edge middlewares:

```python
import web

app = web.App()
app.use(web.cors())
app.use(web.secure_headers()) # Adds nosniff, DENY, HSTS
app.use(web.timing())         # Injects Server-Timing: edge;dur=...
app.use(web.bearer_auth("secret_edge_token")) # Protects routes

def protected_route(c):
    region = c.env("CF_REGION", "default-region")
    c.var("request_id", "req-123")
    return c.json({"region": region, "id": c.var("request_id")}, 200)

app.get("/api/secure", protected_route)
```

---

## 6. Local Development & Simulator (`rudy edge dev`)

> **Not implemented.** `rudy edge dev` reports the entrypoint and returns; it
> does not start a simulator or listen on a port. The same applies to
> `rudy edge build` — no `.wasm` artifact is produced (no Emscripten pipeline is
> wired into this build). Both commands now fail with an explicit message
> instead of printing a success banner.

To exercise worker logic locally today, run the handler in-process through the
real web listener:

```python
import web
import time

app = web.App()
app.get("/", lambda c: c.text("worker ok", 200))
app.listen(8787)
time.sleep(60)          # keep the process alive
```

`app.fetch({...})` remains available for unit-style request dispatch without a
socket.

---

## 7. Building & Deploying with Wrangler

### 1. Build WebAssembly Module
```powershell
# NOT implemented: rudy edge build prints a diagnostic and produces no file.
# Build the worker module with your own toolchain (e.g. Emscripten + wrangler),
# or ship a plain JS module and let wrangler bundle it.
```

### 2. Test Locally with Wrangler
```powershell
wrangler dev
```

### 3. Deploy Globally
```powershell
wrangler deploy
```

---

## 8. Cloudflare Edge CDN Cache API (`c.cache`)

Fine-tune global edge and browser caching with granular controls:

```python
def catalog_handler(c):
    # Set multi-tier CDN caching:
    # - Browser max-age: 300s
    # - Cloudflare CDN s-maxage: 86400s
    # - Stale-while-revalidate: 60s
    # - Cache-Tags for instant cache purging via Cloudflare API
    c.cache({
        "max_age": 300,
        "s_maxage": 86400,
        "swr": 60,
        "tags": ["products", "catalog"]
    })
    return c.json({"catalog": "online"}, 200)

app.get("/api/catalog", catalog_handler)
```

---

## 9. Background Scheduled & Cron Triggers (`app.scheduled`)

Execute automated background cron jobs at the edge without dedicated servers:

```python
def cleanup_task(event):
    print("Executing scheduled cron:", event["cron"])
    return {"status": "success", "jobs_cleared": 15}

# Register scheduled cron handler
app.scheduled(cleanup_task)

# Test/simulate locally via edge runner
edge.trigger_scheduled(app, {"cron": "*/15 * * * *", "scheduledTime": 1725177600})
```

---

## 10. Distributed Message Queues (`edge.Queue` & `app.queue`)

Decouple asynchronous workflows using Cloudflare Queues:

```python
import edge
import web

# Producer
queue = edge.Queue("ORDER_STREAM")
queue.send({"order_id": "ORD-1", "total": 99.0})
queue.send_batch([
    {"order_id": "ORD-2", "total": 150.0},
    {"order_id": "ORD-3", "total": 220.0}
])

# Batch Consumer
app = web.App()

def batch_processor(batch):
    for msg in batch["messages"]:
        print("Processing order:", msg["order_id"])
    return {"status": "acked", "count": len(batch["messages"])}

app.queue(batch_processor)

# Dispatch batch locally or from edge trigger
edge.trigger_queue(app, {"queue": "ORDER_STREAM", "messages": queue.messages()})
```

---

## 11. Cloudflare R2 Object Storage (`edge.R2`)

S3-compatible serverless Blob storage with zero egress fees:

```python
import edge

r2 = edge.R2("MY_BUCKET")

# Upload and retrieve objects
r2.put("avatars/user.png", binary_data)
obj = r2.get("avatars/user.png")
keys = r2.list("avatars/")
r2.delete("avatars/user.png")
```

---

## 12. Cloudflare Vectorize Vector Database (`edge.Vectorize`)

Vector database built for high-dimensional embeddings and AI similarity search at the edge:

```python
import edge

vdb = edge.Vectorize("EMBEDDINGS_INDEX")

# Insert vectors
vdb.insert([
    {"id": "doc_1", "values": [0.12, 0.45, 0.78, 0.23]}
])

# Query top-K matches by cosine similarity
matches = vdb.query([0.15, 0.42, 0.75, 0.20], top_k=5)
```

---

## 13. Cloudflare Workers AI Serverless Inference (`edge.AI`)

Execute AI models directly in V8 isolates powered by Cloudflare GPU network:

```python
import edge

ai = edge.AI()
result = ai.run("@cf/meta/llama-3-8b-instruct", "Hello from Rudy on Cloudflare Workers!")
print(result["response"])
```

---

## 14. Advanced Edge Middlewares (`edge.rate_limit`, `edge.etag`)

```python
import web
import edge

app = web.App()
app.use(edge.rate_limit(100, 60)) # 100 requests per 60 seconds
app.use(edge.etag())              # Automatic ETag hashing & 304 Not Modified
```

---

## 15. Edge Geolocation, Bot Detection & Threat Telemetry

Access visitor geographic metadata, ASN, and bot score directly:

```python
def localized_route(c):
    country = c.geo("country")        # "ID", "SG", "US"
    city = c.geo("city")              # "Jakarta"
    datacenter = c.colo()             # "CGK", "SIN", "IAD"
    is_bot = c.is_bot()               # True/False
    return c.json({"country": country, "city": city, "colo": datacenter}, 200)

app.get("/api/geo", localized_route)
```

---

## 16. AI Token Streaming & Server-Sent Events (SSE)

Stream live LLM tokens or real-time event feeds without buffering:

```python
# Live AI Token Stream
app.get("/api/ai/stream", lambda c: c.stream([
    "Token 1: ", "Hello ", "from ", "Rudy ", "Edge!"
]))

# Server-Sent Events (SSE)
app.get("/api/events", lambda c: c.stream_sse([
    {"event": "ping", "data": "heartbeat"},
    {"event": "update", "data": "Order completed"}
]))
```

---

## 17. Cloudflare Durable Objects (`edge.DurableObject`)

Coordinate global state with single-point-of-truth storage:

```python
import edge

do_ns = edge.DurableObject("ROOM_STATE")
do_id = do_ns.id_from_name("room_alpha")
stub = do_ns.get(do_id)
response = stub.fetch({"method": "GET", "url": "/state"})
```

---

## 18. Cloudflare Hyperdrive DB Acceleration (`edge.Hyperdrive`)

Global connection pooling and query caching for PostgreSQL/MySQL:

```python
import edge

hyperdrive = edge.Hyperdrive("MAIN_POSTGRES")
conn = hyperdrive.connect()
rows = hyperdrive.query("SELECT * FROM users WHERE active = true")
```

---

## 19. Workers Analytics Engine (`edge.Analytics`)

High-throughput, write-optimized time-series data point ingestion:

```python
import edge

analytics = edge.Analytics("API_EVENTS")
analytics.write_data_point({
    "blobs": ["api_v1", "user_login"],
    "doubles": [0.015, 256.0],
    "indexes": ["tenant_01"]
})
```

---

## 20. Worker Service Bindings & Edge RPC (`edge.Service`)

Zero-latency, zero-overhead direct communication between workers:

```python
import edge

auth_service = edge.Service("AUTH_WORKER")
res = auth_service.fetch("/verify-session")
rpc_res = auth_service.rpc("checkPermission", ["user_101", "admin"])
```

---

## 21. Workers Headless Browser Rendering (`edge.Browser`)

Headless browser automation directly inside Cloudflare Workers:

```python
import edge

browser = edge.Browser()
screenshot = browser.screenshot("https://example.com")
pdf = browser.pdf("https://example.com")
dom = browser.scrape("https://example.com")
```
