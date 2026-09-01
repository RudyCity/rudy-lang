# Rudy SSL & Native TLS Security Engine (`import ssl`)

The `ssl` and `http_server` modules provide native TLS 1.3 encryption, certificate verification, and self-signed certificate generation directly in ANSI C11.

---

## 1. Quick Start

```python
import ssl

# 1. Verify SSL Availability
print("SSL Engine Ready:", ssl.is_available())

# 2. Generate Development Certificate
cert = ssl.create_cert("rudy.dev")
print("Domain:", cert["domain"])
print("TLS Version:", cert["tls_version"])
print("Validity:", cert["valid_days"], "days")
```

---

## 2. HTTPS Server Hosting

You can run secure HTTPS servers using `runHttpsServer`:
```python
import http_server

# Run HTTPS on port 8443 with TLS 1.3
http_server.run(8443)
```
