---
name: rudy-enterprise
description: Enterprise distributed systems, OpenTelemetry tracing, Prometheus metrics, RFC 7519 HMAC-SHA256 JWT, RBAC, tamper-evident hash-chained audit logging, ring-buffer FIFO queues with Dead-Letter Queue (DLQ), topic pub/sub, circuit breakers, token bucket rate limiters, exponential retry, L1 LRU cache with TTL, Redlock distributed mutual exclusion, and single-flight stampede defense in RudyLang (v7.57.0+).
---

# Rudy Enterprise Distributed Systems & Observability Skill

RudyLang provides a zero-dependency, pure ANSI C11 enterprise distributed systems runtime designed for high-availability cloud deployments, mission-critical microservices, and regulatory compliance environments.

## 1. OpenTelemetry Distributed Tracing (`import telemetry`, `import otel`)

### W3C Trace Context Propagation
Rudy generates and propagates standard W3C `traceparent` headers (`00-<trace_id>-<span_id>-01`).

```python
import telemetry
import otel

# Start root or child span
span = telemetry.start_span("checkout_flow", parent_id="")
trace_id = span["trace_id"]
span_id = span["span_id"]
header = span["traceparent"]

# Parse incoming W3C traceparent header in HTTP endpoints
ctx = otel.parse_traceparent(header)
if ctx["valid"]:
    print("Remote trace:", ctx["trace_id"])

# Complete span execution
telemetry.end_span(span_id)
```

## 2. Prometheus Observability & Cloud Health (`import prometheus`, `import telemetry`)

```python
import prometheus
import telemetry

# Metric instruments
prometheus.counter("http_requests_total", 1.0, 'method="POST",status="200"', "Total requests")
prometheus.gauge("memory_allocated_bytes", 64000000.0, 'pool="heap"', "Allocated memory")
prometheus.histogram("http_request_duration_seconds", 0.025, 'handler="api"', "Latency")

# Scrape endpoint (/metrics) text exposition output
metrics_payload = prometheus.export_metrics()

# Kubernetes cloud probes
health = telemetry.health_check()
is_live = telemetry.livez()
is_ready = telemetry.readyz()
```

## 3. Enterprise Security, JWT & RBAC (`import auth`, `import security`)

```python
import auth
import security

# RFC 7519 HMAC-SHA256 JWT
token = auth.jwt_encode({"user_id": 42, "role": "admin"}, "secret_key", 7200)
claims = auth.jwt_decode(token, "secret_key")

# Role-Based Access Control (RBAC) with wildcards
auth.rbac_define("admin", ["users:read", "users:write", "billing:*"])
can_charge = auth.rbac_check("admin", "billing:charge") # True

# Sensitive PII / Credential Masking
clean_json = security.mask('{"user": "alice", "password": "SuperSecretPassword"}')
```

## 4. Tamper-Evident SHA-256 Audit Logging (`import audit`)

Provides immutable, cryptographically backward-chained audit events for SOC 2, HIPAA, and ISO 27001 compliance.

```python
import audit

# Record audit log entry
entry = audit.log("AUTH_LOGIN", "usr_1001", "login_success", "auth_srv", '{"ip":"10.0.0.1"}')
print("Hash:", entry["hash"])
print("Prev Hash:", entry["prev_hash"])

# Verify cryptographic audit trail
is_untampered = audit.verify_chain() # True
```

## 5. High-Throughput Message Queue & DLQ Streaming (`import queue`, `import messaging`)

```python
import queue
import messaging

# Thread-safe ring-buffer queue with retry limit & DLQ target
queue.create("orders", 10000, 3, "orders.dlq")
msg_id = queue.push("orders", '{"order_id": 99}', '{"trace_id": "t1"}')

# Message Consumption & ACK / NACK / DLQ
msg = queue.pop("orders")
if msg != None:
    # Process message
    queue.ack("orders", msg["id"])
else:
    queue.nack("orders", msg["id"], False) # Diverts to DLQ

# Topic Pub/Sub with Consumer Group Broadcast
messaging.publish("events_topic", '{"type": "user_created"}', "{}")
event = messaging.subscribe("events_topic", "analytics_group")
```

## 6. Distributed Resilience & Circuit Breakers (`import resilience`, `import breaker`)

```python
import resilience

# Circuit Breaker: (name, failure_rate_threshold, recovery_timeout_sec, half_open_success_threshold)
resilience.circuit_breaker("payment_api", 0.5, 5, 3)

resilience.breaker_success("payment_api")
resilience.breaker_failure("payment_api")

state = resilience.breaker_state("payment_api")
print("State:", state["state"]) # CLOSED, OPEN, or HALF_OPEN
print("Available:", state["is_available"])

# Token Bucket Rate Limiter: (name, capacity, refill_rate_per_sec)
resilience.rate_limiter("api_gw", 1000.0, 50.0)
if resilience.acquire("api_gw", 1.0):
    print("Allowed")

# Exponential Retry Configuration with Jitter
retry_opts = resilience.retry(5, 50, 2000, True)
```

## 7. Multi-Tier Cache & Redlock Mutex (`import cache`)

```python
import cache

# In-Memory L1 LRU Cache with TTL
cache.set("session:token_99", '{"user_id": 42}', 300)
val = cache.get("session:token_99")
cache.delete("session:token_99")
stats = cache.stats()

# Redlock Distributed Lock Simulation
lock = cache.lock("resource_db_sync", 10000) # 10s lease
if lock["acquired"]:
    # Run critical section
    cache.unlock("resource_db_sync", lock["token"])

# Single-Flight Cache Stampede Protection
flight = cache.single_flight("compute_heavy_stats")
```

## 8. Enterprise Web Middlewares & Route Guards (v7.90.0+, `import web`)

Provides C-native enterprise security guards, distributed tracing correlation, and IP-level access controls.

```python
import web

app = web.App()

# 1. Monotonic distributed tracing correlation ID (X-Request-Id header & c.var("request_id"))
app.use(web.request_id())

# 2. Reverse-proxy aware IP access control (CF-Connecting-IP, X-Forwarded-For, X-Real-IP)
app.use(web.ip_filter({
    "deny": ["203.0.113.50"],
    "allow": ["127.0.0.1", "192.168.1.100"]
}))

# 3. Built-in RFC 7519 HMAC-SHA256 JWT Authentication Guard
# Automatically extracts Bearer token, validates signature, exp, and injects c.var("jwt_payload") / c.var("user_id")
jwt_guard = web.jwt_auth("enterprise_jwt_secret")

# 4. Variadic per-route guards with sequential short-circuiting
def role_guard(c):
    payload = c.var("jwt_payload")
    if not payload or payload.get("role") != "admin":
        return c.json({"error": "Forbidden: Requires admin role"}, 403)

def secure_handler(c):
    return c.json({"status": "authorized", "user": c.var("user_id")})

app.get("/api/v1/secure", jwt_guard, role_guard, secure_handler)
```

