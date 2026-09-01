# Rudy Enterprise Architecture (v7.57.0+)

RudyLang provides a battle-tested, enterprise-grade runtime architecture written in pure ANSI C11, engineered for high-availability cloud deployments, mission-critical distributed systems, and strict compliance environments.

---

## 1. OpenTelemetry Distributed Tracing & Prometheus Observability

### Distributed Tracing (`import telemetry`, `import otel`)
Rudy natively generates W3C-compliant `traceparent` headers and manages distributed span context propagation across microservices.

```python
import telemetry
import otel

# Start a root or child span
span = telemetry.start_span("process_payment", parent_id="")
print("Trace ID:", span["trace_id"])
print("Span ID:", span["span_id"])
print("W3C Header:", span["traceparent"]) # 00-4f...-a1...-01

# Parse incoming HTTP W3C traceparent headers
context = otel.parse_traceparent(span["traceparent"])
if context["valid"]:
    print("Remote Trace ID:", context["trace_id"])

# End span and record execution latency
telemetry.end_span(span["span_id"])
```

### Prometheus Metrics Exposition (`import prometheus`)
Expose production metrics in the standard Prometheus text exposition format ready for `/metrics` endpoints.

```python
import prometheus

# Metrics instrumentation
prometheus.counter("http_requests_total", 1.0, 'method="POST",path="/checkout"', "Total HTTP requests")
prometheus.gauge("jvm_memory_used_bytes", 128000000.0, 'area="heap"', "Heap memory allocated")
prometheus.histogram("http_request_duration_seconds", 0.034, 'status="200"', "Latency distribution")

# Scrape endpoint output
metrics_text = prometheus.export_metrics()
print(metrics_text)
```

### Cloud Health Probes
```python
import telemetry

health = telemetry.health_check()
print("Status:", health["status"])       # UP
print("Liveness:", telemetry.livez())    # True
print("Readiness:", telemetry.readyz())  # True
```

---

## 2. Enterprise Security, JWT, RBAC & Audit Logging

### RFC 7519 HMAC-SHA256 JWT (`import auth`)
Zero-dependency native JSON Web Token generation and cryptographic signature validation.

```python
import auth

# Encode token with expiration TTL
payload = {"user_id": 101, "role": "admin"}
token = auth.jwt_encode(payload, "my_super_secret_key", 3600)

# Verify signature and decode claims
claims = auth.jwt_decode(token, "my_super_secret_key")
print("Valid:", claims["valid"])
print("Algorithm:", claims["algorithm"])
```

### Role-Based Access Control (RBAC)
```python
import auth

# Define role permissions with wildcard support
auth.rbac_define("admin", ["users:read", "users:write", "billing:*"])
auth.rbac_define("editor", ["articles:*", "media:upload"])

# Check permissions
can_edit = auth.rbac_check("admin", "billing:invoice_download") # True
```

### Tamper-Evident SHA-256 Chained Audit Logs (`import audit`)
Immutable audit event recording with cryptographic backward hash-chaining to ensure regulatory compliance (SOC 2, HIPAA, ISO 27001).

```python
import audit

# Log sensitive security event
entry = audit.log("PAYMENT_EXECUTION", "usr_99", "charge_card", "stripe_gateway", '{"amount": 500}')
print("Current Event Hash:", entry["hash"])
print("Previous Block Hash:", entry["prev_hash"])

# Verify cryptographic audit trail integrity
is_valid = audit.verify_chain() # True
```

### Data Masking (`import security`)
Redact sensitive PII, API tokens, and passwords from log streams.

```python
import security

raw = '{"username": "alice", "password": "Secret123!", "apikey": "key_999"}'
masked = security.mask(raw)
# password and apikey values are masked automatically
```

---

## 3. High-Throughput Message Queue & DLQ Streaming

### FIFO Queues & Dead-Letter Queue (`import queue`)
Thread-safe, bounded ring-buffer queues with explicit ACK/NACK protocol and automatic DLQ routing.

```python
import queue

# Create queue with max size, retry count, and DLQ target
queue.create("orders", 10000, 3, "orders.dlq")

# Push message
msg_id = queue.push("orders", '{"order_id": 42, "total": 120.0}', '{"trace_id": "abc"}')

# Consume and Ack
msg = queue.pop("orders")
if msg != None:
    print("Processing payload:", msg["payload"])
    queue.ack("orders", msg["id"])
else:
    queue.nack("orders", msg["id"], False) # Diverts to DLQ
```

### Topic Pub/Sub (`import messaging`)
```python
import messaging

messaging.publish("user_signups", '{"user_id": 404}', '{"region": "us-east"}')
event = messaging.subscribe("user_signups", "notification_workers")
```

---

## 4. Distributed Resilience, Circuit Breakers & Rate Limiters

### Circuit Breaker (`import resilience`, `import breaker`)
Automatic fault isolation preventing cascading failures across downstream services.

```python
import resilience

# Initialize circuit breaker: (name, failure_rate_threshold, recovery_time_sec, half_open_success_threshold)
resilience.circuit_breaker("payment_api", 0.5, 5, 3)

# Record health events
resilience.breaker_success("payment_api")
resilience.breaker_failure("payment_api")

# Inspect state (CLOSED, OPEN, HALF_OPEN)
state = resilience.breaker_state("payment_api")
print("State:", state["state"])
print("Is Available:", state["is_available"])
```

### Token Bucket Rate Limiter
```python
import resilience

# Create rate limiter: (name, capacity, refill_rate_per_sec)
resilience.rate_limiter("api_gateway", 1000.0, 50.0)

if resilience.acquire("api_gateway", 1.0):
    print("Request allowed")
```

### Exponential Retry with Jitter
```python
import resilience

config = resilience.retry(5, 50, 2000, True)
print("Strategy:", config["strategy"]) # exponential_backoff
```

---

## 5. Multi-Tier Cache & Redlock Distributed Mutex

### L1 LRU Cache with TTL (`import cache`)
High-performance in-memory caching with automatic eviction.

```python
import cache

# Cache key with 60-second TTL
cache.set("user:42:profile", '{"name": "Alice"}', 60)

profile = cache.get("user:42:profile")
stats = cache.stats()
print("Cache Hits:", stats["hits"])
print("Active Keys:", stats["active_keys"])
```

### Distributed Redlock Mutex
Mutual exclusion across distributed processes.

```python
import cache

# Acquire distributed lease
lock = cache.lock("resource_db_migration", 15000) # 15s TTL
if lock["acquired"]:
    print("Lease acquired! Token:", lock["token"])
    # Run critical work...
    cache.unlock("resource_db_migration", lock["token"])
```

### Single-Flight Stampede Defense
```python
import cache

# Guard against duplicate concurrent DB queries
flight = cache.single_flight("heavy_query_aggregates")
```
