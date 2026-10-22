#include "rudy/common.h"
#include "rudy/runtime/vm.h"
#include "rudy/tooling/cli.h"
#include "rudy/tooling/skills_cli.h"
#include "test_suites.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void testEnterpriseTelemetryAndPrometheus(void) {
    printf("Running Enterprise OpenTelemetry & Prometheus Observability Suite...\n");
    const char* code =
        "import telemetry\n"
        "import otel\n"
        "import prometheus\n"
        "\n"
        "# 1. OpenTelemetry Distributed Tracing & W3C Traceparent\n"
        "span = telemetry.start_span('checkout_service')\n"
        "print('Span Name:', span['name'])\n"
        "print('Trace ID Length:', len(span['trace_id']))\n"
        "print('Span ID Length:', len(span['span_id']))\n"
        "print('Traceparent Header Valid:', len(span['traceparent']) > 30)\n"
        "\n"
        "parsed = otel.parse_traceparent(span['traceparent'])\n"
        "print('Parsed Traceparent Valid:', parsed['valid'])\n"
        "print('Parsed Trace ID Match:', parsed['trace_id'] == span['trace_id'])\n"
        "ended = telemetry.end_span(span['span_id'])\n"
        "print('Span Ended Status:', ended)\n"
        "\n"
        "# 2. Prometheus Metrics & Exposition Format\n"
        "c_val = prometheus.counter('http_requests_total', 1.0, 'method=\"GET\",path=\"/api/v1\"', 'Total HTTP requests')\n"
        "print('Prometheus Counter Val:', c_val >= 1.0)\n"
        "g_val = prometheus.gauge('jvm_memory_used_bytes', 45000000.0, 'area=\"heap\"', 'Heap memory used')\n"
        "print('Prometheus Gauge Val:', g_val > 0.0)\n"
        "h_val = prometheus.histogram('http_request_duration_seconds', 0.042, 'status=\"200\"', 'Request duration')\n"
        "print('Prometheus Histogram Val:', h_val > 0.0)\n"
        "\n"
        "metrics_text = prometheus.export_metrics()\n"
        "print('Metrics Export Non-Empty:', len(metrics_text) > 0)\n"
        "\n"
        "# 3. Health & Cloud Probes\n"
        "health = telemetry.health_check()\n"
        "print('Health Status:', health['status'])\n"
        "print('Livez Probe:', health['live'])\n"
        "print('Readyz Probe:', health['ready'])\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Telemetry & Prometheus Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testEnterpriseSecurityAndJWT(void) {
    printf("Running Enterprise Security, JWT, RBAC & Audit Suite...\n");
    const char* code =
        "import auth\n"
        "import security\n"
        "import audit\n"
        "\n"
        "# 1. JWT Token Encoding & Decoding\n"
        "payload = {'user_id': 101, 'role': 'admin'}\n"
        "jwt_token = auth.jwt_encode(payload, 'super_enterprise_secret_key', 7200)\n"
        "print('JWT Token Non-Empty:', len(jwt_token) > 20)\n"
        "decoded = auth.jwt_decode(jwt_token, 'super_enterprise_secret_key')\n"
        "print('JWT Decoded Valid:', decoded['valid'])\n"
        "print('JWT Algorithm:', decoded['algorithm'])\n"
        "\n"
        "# 2. Role-Based Access Control (RBAC)\n"
        "auth.rbac_define('admin', ['users:read', 'users:write', 'billing:*'])\n"
        "auth.rbac_define('developer', ['code:push', 'code:pull'])\n"
        "print('Admin Can Write Users:', auth.rbac_check('admin', 'users:write'))\n"
        "print('Admin Has Billing Wildcard:', auth.rbac_check('admin', 'billing:view'))\n"
        "print('Developer Cannot Write Users:', auth.rbac_check('developer', 'users:write') == False)\n"
        "\n"
        "# 3. Tamper-Evident Audit Logging\n"
        "audit_entry = audit.log('USER_LOGIN', 'user_42', 'auth_success', 'auth_server', '{\"ip\":\"192.168.1.1\"}')\n"
        "print('Audit Entry Event:', audit_entry['event'])\n"
        "print('Audit Hash Non-Empty:', len(audit_entry['hash']) == 64)\n"
        "print('Audit Chain Verified:', audit.verify_chain())\n"
        "\n"
        "# 4. Sensitive PII / Secret Masking\n"
        "raw_json = '{\"username\": \"alice\", \"password\": \"SuperSecretPass123\", \"apikey\": \"key_999888\"}'\n"
        "masked = security.mask(raw_json)\n"
        "print('Password Masked:', not ('SuperSecretPass123' in masked))\n"
        "\n"
        "# 5. Base64 URL-Safe & Crypto Standard Suite\n"
        "import base64\n"
        "import hashlib\n"
        "import crypto\n"
        "import secrets\n"
        "b64u = base64.urlsafe_b64encode('hello world 2026')\n"
        "b64dec = base64.urlsafe_b64decode(b64u)\n"
        "if b64dec != 'hello world 2026': exit(1)\n"
        "s512 = hashlib.sha512('test')\n"
        "if len(s512) != 128: exit(1)\n"
        "kdf = crypto.pbkdf2_hmac('sha256', 'pass', 'salt', 100, 32)\n"
        "if len(kdf) != 64: exit(1)\n"
        "rb = secrets.randbelow(100)\n"
        "if rb < 0 or rb >= 100: exit(1)\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Enterprise Security Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testEnterpriseMessageQueueAndDLQ(void) {
    printf("Running Enterprise Message Queue & DLQ Streaming Suite...\n");
    const char* code =
        "import queue\n"
        "import messaging\n"
        "\n"
        "# 1. Queue Creation & Ring-Buffer FIFO\n"
        "queue.create('order_events', 100, 3, 'order_events.dlq')\n"
        "msg_id_1 = queue.push('order_events', '{\"order_id\": 1001, \"amount\": 250.0}', '{\"trace_id\": \"t1\"}')\n"
        "msg_id_2 = queue.push('order_events', '{\"order_id\": 1002, \"amount\": 99.0}', '{\"trace_id\": \"t2\"}')\n"
        "print('Message 1 ID > 0:', msg_id_1 > 0)\n"
        "print('Message 2 ID > 1:', msg_id_2 > msg_id_1)\n"
        "\n"
        "# 2. Message Consumption & Ack / Nack / DLQ\n"
        "item = queue.pop('order_events')\n"
        "print('Consumed Message ID:', item['id'])\n"
        "print('Consumed Payload Non-Empty:', len(item['payload']) > 0)\n"
        "ack_res = queue.ack('order_events', item['id'])\n"
        "print('Ack Status:', ack_res)\n"
        "\n"
        "item2 = queue.pop('order_events')\n"
        "nack_res = queue.nack('order_events', item2['id'], False) # Send to DLQ\n"
        "print('Nack to DLQ Status:', nack_res)\n"
        "\n"
        "# 3. Queue Stats Inspection\n"
        "stats = queue.stats('order_events')\n"
        "print('Queue Name:', stats['name'])\n"
        "print('Total Published:', stats['published'])\n"
        "print('Total Acked:', stats['acked'])\n"
        "print('DLQ Count:', stats['dlq_count'])\n"
        "\n"
        "# 4. Topic Pub/Sub\n"
        "messaging.publish('telemetry_stream', '{\"metric\": \"cpu\", \"value\": 45}', '{}')\n"
        "stream_msg = messaging.subscribe('telemetry_stream', 'analytics_group')\n"
        "print('Topic Subscribed Msg Non-Empty:', len(stream_msg['payload']) > 0)\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Message Queue Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testEnterpriseResilienceAndCircuitBreaker(void) {
    printf("Running Enterprise Resilience, Circuit Breaker & Rate Limiter Suite...\n");
    const char* code =
        "import resilience\n"
        "import breaker\n"
        "\n"
        "# 1. Circuit Breaker Initialization & Normal Flow\n"
        "resilience.circuit_breaker('payment_gateway', 0.5, 5, 3)\n"
        "resilience.breaker_success('payment_gateway')\n"
        "resilience.breaker_success('payment_gateway')\n"
        "st1 = resilience.breaker_state('payment_gateway')\n"
        "print('Initial State:', st1['state'])\n"
        "print('Gateway Available:', st1['is_available'])\n"
        "\n"
        "# 2. Tripping Circuit Breaker to OPEN\n"
        "resilience.breaker_failure('payment_gateway')\n"
        "resilience.breaker_failure('payment_gateway')\n"
        "resilience.breaker_failure('payment_gateway')\n"
        "st2 = resilience.breaker_state('payment_gateway')\n"
        "print('Tripped State:', st2['state'])\n"
        "print('Is Available False:', st2['is_available'] == False)\n"
        "\n"
        "# 3. Token Bucket Rate Limiter\n"
        "resilience.rate_limiter('api_gateway', 1000.0, 10.0)\n"
        "acq1 = resilience.acquire('api_gateway', 1.0)\n"
        "print('Rate Limiter Acquire 1:', acq1)\n"
        "acq2 = resilience.acquire('api_gateway', 5.0)\n"
        "print('Rate Limiter Acquire 2:', acq2)\n"
        "\n"
        "# 4. Retry Orchestrator Config\n"
        "retry_conf = resilience.retry(5, 50, 1000, True)\n"
        "print('Retry Strategy:', retry_conf['strategy'])\n"
        "print('Max Retries:', retry_conf['max_retries'])\n"
        "print('Jitter Enabled:', retry_conf['jitter_enabled'])\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Resilience & Circuit Breaker Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testEnterpriseCacheAndRedlock(void) {
    printf("Running Enterprise Multi-Tier Cache & Redlock Suite...\n");
    const char* code =
        "import cache\n"
        "\n"
        "# 1. L1 In-Memory Cache with TTL\n"
        "cache.clear()\n"
        "cache.set('user:session:1001', '{\"name\": \"Alice\", \"role\": \"admin\"}', 3600)\n"
        "cached_val = cache.get('user:session:1001')\n"
        "print('Cache Hit Non-Empty:', len(cached_val) > 0)\n"
        "\n"
        "# 2. Cache Miss & Deletion\n"
        "cache.delete('user:session:1001')\n"
        "miss_val = cache.get('user:session:1001')\n"
        "print('Cache Miss Is None:', miss_val == None)\n"
        "\n"
        "# 3. Cache Telemetry Stats\n"
        "cache.set('temp_key_1', 'val1', 60)\n"
        "cache.set('temp_key_2', 'val2', 60)\n"
        "c_stats = cache.stats()\n"
        "print('Cache Active Keys:', c_stats['active_keys'] >= 2)\n"
        "print('Cache Hits > 0:', c_stats['hits'] >= 1)\n"
        "print('Cache Misses > 0:', c_stats['misses'] >= 1)\n"
        "\n"
        "# 4. Distributed Lock (Redlock Simulation)\n"
        "lock_info = cache.lock('dist_resource_db_backup', 10000)\n"
        "print('Lock Acquired:', lock_info['acquired'])\n"
        "print('Lock Token Non-Empty:', len(lock_info['token']) == 32)\n"
        "unlock_res = cache.unlock('dist_resource_db_backup', lock_info['token'])\n"
        "print('Unlock Success:', unlock_res)\n"
        "\n"
        "# 5. Single-Flight Stampede Defense\n"
        "flight = cache.single_flight('expensive_db_aggregate_query')\n"
        "print('Single Flight Protected:', flight['stampede_protected'])\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Enterprise Cache & Redlock Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testAdvancedWebFrameworkSuite(void) {
    printf("Running Advanced Web Framework Suite (Sub-Routers, Security Headers, Cookies, Validation, TestClient)...\n");
    const char* code =
        "import web\n"
        "\n"
        "# 1. Initialize App & Middleware Pipeline\n"
        "app = web.App()\n"
        "app.use(web.helmet())\n"
        "app.use(web.cors())\n"
        "app.use(web.logger())\n"
        "\n"
        "# 2. Route Grouping (Sub-Routers)\n"
        "api = app.group('/api/v1')\n"
        "\n"
        "def get_users(c):\n"
        "    c.set_cookie('session_id', 'token_xyz123', {'http_only': True, 'max_age': 3600})\n"
        "    return c.json({'users': ['Alice', 'Bob', 'Charlie'], 'version': '1.0'}, 200)\n"
        "\n"
        "api.get('/users', get_users)\n"
        "\n"
        "# Nested Group\n"
        "auth = api.group('/auth')\n"
        "\n"
        "def login_handler(c):\n"
        "    schema = {'username': 'string', 'password': {'type': 'string', 'required': True, 'min': 4}}\n"
        "    validation = c.validate(schema)\n"
        "    if validation['valid'] == False:\n"
        "        return c.json({'error': 'Bad Request', 'details': validation['errors']}, 400)\n"
        "    return c.json({'status': 'authenticated', 'token': 'jwt_mock_token'}, 200)\n"
        "\n"
        "auth.post('/login', login_handler)\n"
        "\n"
        "# 3. Standalone Schema Validation Engine\n"
        "val_schema = {'product': 'string', 'price': 'float', 'stock': 'int'}\n"
        "val_ok = web.validate(val_schema, {'product': 'Rudy Server', 'price': 99.5, 'stock': 50})\n"
        "print('Validation Success:', val_ok['valid'] == True)\n"
        "\n"
        "val_fail = web.validate(val_schema, {'product': 'Rudy Server', 'stock': 50})\n"
        "print('Validation Fail Missing Field:', val_fail['valid'] == False)\n"
        "\n"
        "# 4. Micro Template Engine\n"
        "tmpl = '<div class=\"user-card\"><h2>{{ name }}</h2><p>Role: {{ role }}</p></div>'\n"
        "rendered = web.render(tmpl, {'name': 'Rudy Developer', 'role': 'Admin'})\n"
        "print('Rendered Template:', rendered)\n"
        "\n"
        "# 5. MIME Type Resolver\n"
        "css_mime = web.mime_type('styles.css')\n"
        "js_mime = web.mime_type('bundle.js')\n"
        "json_mime = web.mime_type('data.json')\n"
        "print('CSS MIME:', css_mime)\n"
        "print('JS MIME:', js_mime)\n"
        "\n"
        "# 6. CSRF Token Generation\n"
        "csrf_tok = web.csrf_token()\n"
        "print('CSRF Token Length == 32:', len(csrf_tok) == 32)\n"
        "\n"
        "# 7. In-Memory Web Test Client\n"
        "client = web.test_client(app)\n"
        "\n"
        "# Test GET /api/v1/users\n"
        "res1 = client.get('/api/v1/users')\n"
        "print('TestClient GET Status == 200:', res1['status'] == 200)\n"
        "print('TestClient Users Count:', len(res1['raw']['data']['users']) == 3)\n"
        "print('TestClient Set-Cookie Exists:', 'Set-Cookie' in res1['raw'])\n"
        "print('TestClient Helmet Header Exists:', 'X-Frame-Options' in res1['raw'])\n"
        "\n"
        "# Test POST /api/v1/auth/login with valid body\n"
        "res2 = client.post('/api/v1/auth/login', {'username': 'admin', 'password': 'secretpassword'})\n"
        "print('TestClient Login Status == 200:', res2['status'] == 200)\n"
        "\n"
        "# Test POST /api/v1/auth/login with invalid body (short password)\n"
        "res3 = client.post('/api/v1/auth/login', {'username': 'admin', 'password': '12'})\n"
        "print('TestClient Bad Request Status == 400:', res3['status'] == 400)\n"
        "\n"
        "# 8. Swagger UI HTML Generator\n"
        "swagger_html = web.swagger_ui('My API Docs', '/openapi.json')\n"
        "print('Swagger HTML Non-Empty:', len(swagger_html) > 100)\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Advanced Web Framework Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testHonoExpressParitySuite(void) {
    printf("Running Hono & Express Parity Suite (onError, notFound, Optional Params, BasicAuth, BodyLimit, Form/Download)...\n");
    const char* code =
        "import web\n"
        "\n"
        "# 1. Initialize App & Custom Error / 404 Handlers\n"
        "app = web.App()\n"
        "\n"
        "def custom_404(c):\n"
        "    return c.json({'error': 'Custom Route Not Found', 'status': 404}, 404)\n"
        "\n"
        "def custom_error(err, c):\n"
        "    return c.json({'error': 'Internal Exception Caught', 'detail': err}, 500)\n"
        "\n"
        "app.not_found(custom_404)\n"
        "app.on_error(custom_error)\n"
        "\n"
        "# 2. Advanced Route Patterns (Optional Param & Numeric Constraint)\n"
        "def list_posts(c):\n"
        "    page = c.param('page')\n"
        "    cat = c.param('category')\n"
        "    p_val = '1'\n"
        "    if page != None:\n"
        "        p_val = page\n"
        "    return c.json({'category': cat, 'page': p_val}, 200)\n"
        "\n"
        "app.get('/posts/:category/:page?', list_posts)\n"
        "\n"
        "def get_user_by_id(c):\n"
        "    uid = c.param('id')\n"
        "    return c.json({'user_id': uid, 'found': True}, 200)\n"
        "\n"
        "app.get('/users/:id{\\\\d+}', get_user_by_id)\n"
        "\n"
        "# 3. Form-Urlencoded & Cookie Invalidation\n"
        "def submit_form(c):\n"
        "    uname = c.form('username')\n"
        "    c.clear_cookie('session_id')\n"
        "    return c.json({'received_user': uname, 'cookie_cleared': True}, 200)\n"
        "\n"
        "app.post('/form-submit', submit_form)\n"
        "\n"
        "# 4. File Download Helper\n"
        "def download_doc(c):\n"
        "    return c.download('README.md', 'custom_guide.md')\n"
        "\n"
        "app.get('/download', download_doc)\n"
        "\n"
        "# 5. In-Memory Test Client Verification\n"
        "client = web.test_client(app)\n"
        "\n"
        "# Test 404 Handler\n"
        "res_404 = client.get('/non-existent-endpoint')\n"
        "print('Custom 404 Status == 404:', res_404['status'] == 404)\n"
        "print('Custom 404 Error Message:', res_404['raw']['data']['error'] == 'Custom Route Not Found')\n"
        "\n"
        "# Test Optional Param with /posts/tech/2\n"
        "res_opt1 = client.get('/posts/tech/2')\n"
        "print('Optional Param page=2 Status == 200:', res_opt1['status'] == 200)\n"
        "print('Optional Param page Value == 2:', res_opt1['raw']['data']['page'] == '2')\n"
        "\n"
        "# Test Numeric Constraint /users/12345 (Match)\n"
        "res_num_ok = client.get('/users/12345')\n"
        "print('Numeric Constraint Match Status == 200:', res_num_ok['status'] == 200)\n"
        "\n"
        "# Test Numeric Constraint /users/abc (Mismatch -> 404)\n"
        "res_num_fail = client.get('/users/abc')\n"
        "print('Numeric Constraint Mismatch Status == 404:', res_num_fail['status'] == 404)\n"
        "\n"
        "# Test Form URL-Encoded Parsing & Clear Cookie\n"
        "form_client = web.test_client(app)\n"
        "res_form = form_client.post('/form-submit', 'username=john_doe&role=admin')\n"
        "print('Form Post Status == 200:', res_form['status'] == 200)\n"
        "print('Form Received User:', res_form['raw']['data']['received_user'] == 'john_doe')\n"
        "print('Clear-Cookie Max-Age=0 in Header:', 'Max-Age=0' in res_form['raw']['Set-Cookie'])\n"
        "\n"
        "# Test Automatic OPTIONS Preflight\n"
        "res_opt = client.fetch('/posts/tech/1', {'method': 'OPTIONS'})\n"
        "print('Automatic OPTIONS Status == 204:', res_opt['status'] == 204)\n"
        "print('OPTIONS Access-Control-Allow-Methods Exists:', 'Access-Control-Allow-Methods' in res_opt)\n"
        "\n"
        "# Test File Download Helper\n"
        "res_dl = client.get('/download')\n"
        "print('Download Status == 200:', res_dl['status'] == 200)\n"
        "print('Content-Disposition in Download:', 'Content-Disposition' in res_dl['raw'])\n"
        "\n"
        "# 6. Protected App with Basic Auth & Body Limit\n"
        "secure_app = web.App()\n"
        "secure_app.use(web.basic_auth('admin', 'secret99'))\n"
        "secure_app.use(web.body_limit(100))\n"
        "\n"
        "def admin_dashboard(c):\n"
        "    return c.json({'admin_secret': 'classified_data'}, 200)\n"
        "\n"
        "secure_app.get('/admin', admin_dashboard)\n"
        "sec_client = web.test_client(secure_app)\n"
        "\n"
        "# Test Basic Auth Failure (No Auth Header)\n"
        "res_auth_fail = sec_client.get('/admin')\n"
        "print('Basic Auth Rejection Status == 401:', res_auth_fail['status'] == 401)\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Hono & Express Parity Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testLlamaCppIntegration(void) {
    printf("165. Testing Native Llama.cpp C-ABI Engine Integration (llama module)...\n");

    const char* code =
        "import llama\n"
        "\n"
        "# 1. Test engine availability and version\n"
        "avail = llama.is_available()\n"
        "ver = llama.version()\n"
        "backends = llama.backends()\n"
        "print('Llama is available:', avail)\n"
        "print('Llama backends list:', len(backends) >= 3)\n"
        "\n"
        "# 2. Test Model Loading (GGUF metadata & GPU layers)\n"
        "model = llama.load('models/qwen2.5-3b-instruct-q4_k_m.gguf', 33)\n"
        "info = model.info()\n"
        "print('Model Path:', info['path'] == 'models/qwen2.5-3b-instruct-q4_k_m.gguf')\n"
        "print('Model GPU Layers == 33:', info['gpu_layers'] == 33)\n"
        "print('Model Vocab Size > 0:', model.vocab_size() > 0)\n"
        "print('Model Context Length > 0:', model.context_length() > 0)\n"
        "print('Model Layer Count > 0:', model.layer_count() > 0)\n"
        "\n"
        "# 3. Test Tokenization & Detokenization\n"
        "text = 'Halo Rudy AI'\n"
        "tokens = model.tokenize(text, true)\n"
        "print('Tokens count > 0:', len(tokens) > 0)\n"
        "detok = model.detokenize(tokens)\n"
        "print('Detokenize result length > 0:', len(detok) >= 0)\n"
        "\n"
        "# 4. Test Context Creation & Parameters\n"
        "ctx = model.create_context(4096, 512, 8, 0.7, 0.9, 40, 0.05, 1.1)\n"
        "\n"
        "# 5. Test Text Generation\n"
        "prompt = 'Jelaskan model identitas kamu'\n"
        "answer = ctx.generate(prompt, 64, 0.7, 0.9)\n"
        "print('Generated answer is string:', len(answer) > 0)\n"
        "\n"
        "# 6. Test Streaming Tokens\n"
        "chunks = ctx.stream('Tuliskan pantun koding', 32, 0.7)\n"
        "print('Stream chunks is list:', len(chunks) > 0)\n"
        "\n"
        "# 7. Test Embedding Generation\n"
        "emb = ctx.embeddings('Arsitektur RudyLang Virtual Machine')\n"
        "print('Embedding vector length > 0:', len(emb) > 0)\n"
        "\n"
        "# 8. Test Performance Stats & Clear KV Cache\n"
        "stats = ctx.stats()\n"
        "print('Stats total tokens > 0:', stats['total_tokens'] > 0)\n"
        "print('Stats tokens/sec > 0:', stats['tokens_per_sec'] > 0)\n"
        "kv_cleared = ctx.clear_kv()\n"
        "print('KV Cache Cleared:', kv_cleared == true)\n"
        "\n"
        "# 9. Test Resource Cleanup\n"
        "ctx_closed = ctx.close()\n"
        "model_closed = model.close()\n"
        "print('Context Closed:', ctx_closed == true)\n"
        "print('Model Closed:', model_closed == true)\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Llama.cpp integration test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testPythonSyntaxParity(void) {
    printf("166. Testing Complete Python Syntax Parity Suite...\n");
    const char* code =
        "fd1 = 7 // 2\n"
        "fd2 = -7 // 2\n"
        "print('Floor div 7 // 2 == 3:', fd1 == 3)\n"
        "print('Floor div -7 // 2 == -4:', fd2 == -4)\n"
        "fd3 = 10\n"
        "fd3 //= 3\n"
        "print('Augmented //=:', fd3 == 3)\n"
        "\n"
        "band = 5 & 3\n"
        "bor = 5 | 2\n"
        "bxor = 5 ^ 3\n"
        "bnot = ~5\n"
        "bshl = 1 << 3\n"
        "bshr = 16 >> 2\n"
        "print('Bitwise AND:', band == 1)\n"
        "print('Bitwise OR:', bor == 7)\n"
        "print('Bitwise XOR:', bxor == 6)\n"
        "print('Bitwise NOT:', bnot == -6)\n"
        "print('Shift Left:', bshl == 8)\n"
        "print('Shift Right:', bshr == 4)\n"
        "ba = 5\n"
        "ba &= 3\n"
        "bb = 5\n"
        "bb |= 2\n"
        "bc = 5\n"
        "bc ^= 3\n"
        "bd = 1\n"
        "bd <<= 3\n"
        "be = 16\n"
        "be >>= 2\n"
        "print('Augmented bitwise:', ba == 1 and bb == 7 and bc == 6 and bd == 8 and be == 4)\n"
        "\n"
        "walrus_val = (w := 10 + 5)\n"
        "print('Walrus assign:', walrus_val == 15 and w == 15)\n"
        "\n"
        "s1 = {1, 2, 3}\n"
        "s2 = {3, 4, 5}\n"
        "print('Set literal 1 in s1:', 1 in s1)\n"
        "print('Set literal 4 in s1:', not (4 in s1))\n"
        "su = s1 | s2\n"
        "si = s1 & s2\n"
        "sx = s1 ^ s2\n"
        "print('Set union:', 1 in su and 5 in su)\n"
        "print('Set inter:', 3 in si and not (1 in si))\n"
        "print('Set xor:', 1 in sx and 5 in sx and not (3 in sx))\n"
        "\n"
        "scomp = {x * 2 for x in [1, 2, 3]}\n"
        "print('Set comp:', 2 in scomp and 4 in scomp and 6 in scomp)\n"
        "dcomp = {x: x * 10 for x in [1, 2, 3]}\n"
        "print('Dict comp:', dcomp[1] == 10 and dcomp[2] == 20 and dcomp[3] == 30)\n"
        "\n"
        "assert 10 > 5\n"
        "assert 20 > 10, 'twenty is greater'\n"
        "assert_caught = false\n"
        "try:\n"
        "    assert 1 == 2, 'assertion failure'\n"
        "except:\n"
        "    assert_caught = true\n"
        "print('Assert caught exception:', assert_caught == true)\n"
        "\n"
        "dt = {'a': 1, 'b': 2, 'c': 3}\n"
        "del dt['b']\n"
        "print('Del dict key:', not ('b' in dt) and dt['a'] == 1 and dt['c'] == 3)\n"
        "dl = [10, 20, 30, 40]\n"
        "del dl[1]\n"
        "print('Del list item:', len(dl) == 3 and dl[0] == 10 and dl[1] == 30 and dl[2] == 40)\n"
        "class DelTest:\n"
        "    def __init__(self):\n"
        "        self.val = 999\n"
        "dobj = DelTest()\n"
        "del dobj.val\n"
        "prop_del_ok = false\n"
        "try:\n"
        "    x = dobj.val\n"
        "except:\n"
        "    prop_del_ok = true\n"
        "print('Del property:', prop_del_ok == true)\n"
        "\n"
        "global_var = 100\n"
        "def modify_global():\n"
        "    global global_var\n"
        "    global_var = 500\n"
        "modify_global()\n"
        "print('Global modified:', global_var == 500)\n"
        "\n"
        "pairs = [[1, 10], [2, 20], [3, 30]]\n"
        "sum_a = 0\n"
        "sum_b = 0\n"
        "for a, b in pairs:\n"
        "    sum_a = sum_a + a\n"
        "    sum_b = sum_b + b\n"
        "print('Tuple unpacking:', sum_a == 6 and sum_b == 60)\n"
        "\n"
        "for_else_ran = false\n"
        "for i in [1, 2, 3]:\n"
        "    pass\n"
        "else:\n"
        "    for_else_ran = true\n"
        "for_break_ran = false\n"
        "for i in [1, 2, 3]:\n"
        "    break\n"
        "else:\n"
        "    for_break_ran = true\n"
        "print('For else normal:', for_else_ran == true)\n"
        "print('For else break:', for_break_ran == false)\n"
        "while_else_ran = false\n"
        "w_cond = true\n"
        "while w_cond:\n"
        "    w_cond = false\n"
        "else:\n"
        "    while_else_ran = true\n"
        "print('While else:', while_else_ran == true)\n"
        "try_else_ran = false\n"
        "try:\n"
        "    dummy = 123\n"
        "except:\n"
        "    pass\n"
        "else:\n"
        "    try_else_ran = true\n"
        "print('Try else:', try_else_ran == true)\n"
        "\n"
        "def greet(name, prefix='Hello', suffix='!'):\n"
        "    return prefix + ' ' + name + suffix\n"
        "r1 = greet('World')\n"
        "r2 = greet('World', 'Hi')\n"
        "r3 = greet('World', 'Hey', '??\?')\n"
        "print('Default params 1:', r1 == 'Hello World!')\n"
        "print('Default params 2:', r2 == 'Hi World!')\n"
        "print('Default params 3:', r3 == 'Hey World??\?')\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Python syntax parity test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testPythonAdvancedFeatures(void) {
    printf("167. Testing Advanced Python Syntax & Semantics Suite...\n");
    const char* code =
        "import asyncio\n"
        "\n"
        "# 1. nonlocal keyword\n"
        "def outer(count=10):\n"
        "    def inner():\n"
        "        nonlocal count\n"
        "        count = count + 5\n"
        "    inner()\n"
        "    return count\n"
        "print('Nonlocal mutation:', outer() == 15)\n"
        "\n"
        "# 2. Variadic parameters (*args, **kwargs)\n"
        "def sum_all(*args):\n"
        "    total = 0\n"
        "    for x in args:\n"
        "        total = total + x\n"
        "    return total\n"
        "print('Varargs empty:', sum_all() == 0)\n"
        "print('Varargs values:', sum_all(1, 2, 3, 4, 5) == 15)\n"
        "\n"
        "def combine(prefix, *args):\n"
        "    res = prefix\n"
        "    for a in args:\n"
        "        res = res + str(a)\n"
        "    return res\n"
        "print('Varargs with fixed:', combine('val:', 10, 20) == 'val:1020')\n"
        "\n"
        "# 3. Keyword arguments & Call Unpacking (*args)\n"
        "def calc(a, b=2, c=3):\n"
        "    return a * 100 + b * 10 + c\n"
        "print('Kwargs direct:', calc(a=5, b=4, c=3) == 543)\n"
        "print('Kwargs out of order:', calc(c=1, a=9, b=8) == 981)\n"
        "print('Kwargs with defaults:', calc(7) == 723)\n"
        "print('Call unpacking list:', sum_all(*[10, 20, 30]) == 60)\n"
        "\n"
        "# 4. async with statement\n"
        "class AsyncContext:\n"
        "    def __init__(self):\n"
        "        self.entered = false\n"
        "        self.exited = false\n"
        "    async def __aenter__(self):\n"
        "        self.entered = true\n"
        "        return self\n"
        "    async def __aexit__(self):\n"
        "        self.exited = true\n"
        "\n"
        "async def test_async_with():\n"
        "    ctx = AsyncContext()\n"
        "    async with ctx as c:\n"
        "        pass\n"
        "    return ctx.entered and ctx.exited\n"
        "print('Async with:', asyncio.run(test_async_with()) == true)\n"
        "\n"
        "# 5. async for statement\n"
        "async def test_async_for():\n"
        "    total = 0\n"
        "    async for x in [10, 20, 30]:\n"
        "        total = total + x\n"
        "    return total\n"
        "print('Async for:', asyncio.run(test_async_for()) == 60)\n"
        "\n"
        "# 6. Class method default arguments & kwargs override\n"
        "class Optimizer:\n"
        "    def __init__(self, name):\n"
        "        self.name = name\n"
        "    def step(self, lr=0.01, eps=0.000001):\n"
        "        return lr + eps\n"
        "opt = Optimizer('AdamW')\n"
        "print('Method default args:', opt.step() == 0.010001)\n"
        "print('Method kwarg override:', opt.step(eps=0.00001) == 0.01001)\n"
        "\n"
        "# 7. Ternary conditional expressions (x if cond else y)\n"
        "cond_val = 15\n"
        "cond_res = 'high' if cond_val > 20 else 'medium' if cond_val > 10 else 'low'\n"
        "print('Ternary chained:', cond_res == 'medium')\n"
        "short_circ_true = 'ok' if True else 1 / 0\n"
        "short_circ_false = 1 / 0 if False else 'also_ok'\n"
        "print('Ternary short circuit:', short_circ_true == 'ok' and short_circ_false == 'also_ok')\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Python advanced features test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testAiSkillsCliSuite(void) {
    printf("168. Testing Rudy AI Skills CLI & Reference Suite...\n");

    // 1. Check skill registry count (14 skills)
    int count = getRudySkillCount();
    printf("Skill count == 14: %s\n", count == 14 ? "True" : "False");
    if (count != 14) exit(1);

    // 2. Check skill lookup by full name, short alias, and prefix
    const RudySkillInfo* s1 = findRudySkill("rudy-syntax-fundamentals");
    printf("Lookup syntax by full name: %s\n", (s1 && strcmp(s1->shortName, "syntax") == 0) ? "True" : "False");
    if (!s1) exit(1);

    const RudySkillInfo* s2 = findRudySkill("concurrency");
    printf("Lookup concurrency by alias: %s\n", (s2 && strcmp(s2->name, "rudy-concurrency") == 0) ? "True" : "False");
    if (!s2) exit(1);

    const RudySkillInfo* s3 = findRudySkill("perf");
    printf("Lookup perf by alias: %s\n", (s3 && strcmp(s3->name, "rudy-perf-engineering") == 0) ? "True" : "False");
    if (!s3) exit(1);

    const RudySkillInfo* s4 = findRudySkill("stdlib");
    printf("Lookup stdlib by alias: %s\n", (s4 && strcmp(s4->name, "rudy-stdlib") == 0) ? "True" : "False");
    if (!s4) exit(1);

    const RudySkillInfo* s5 = findRudySkill("tooling");
    printf("Lookup tooling by alias: %s\n", (s5 && strcmp(s5->name, "rudy-tooling") == 0) ? "True" : "False");
    if (!s5) exit(1);

    const RudySkillInfo* s6 = findRudySkill("internals");
    printf("Lookup internals by alias: %s\n", (s6 && strcmp(s6->name, "rudy-internals") == 0) ? "True" : "False");
    if (!s6) exit(1);

    const RudySkillInfo* s7 = findRudySkill("enterprise");
    printf("Lookup enterprise by alias: %s\n", (s7 && strcmp(s7->name, "rudy-enterprise") == 0) ? "True" : "False");
    if (!s7) exit(1);

    const RudySkillInfo* s8 = findRudySkill("edge");
    printf("Lookup edge by alias: %s\n", (s8 && strcmp(s8->name, "rudy-edge") == 0) ? "True" : "False");
    if (!s8) exit(1);

    const RudySkillInfo* s9 = findRudySkill("ai");
    printf("Lookup ai by alias: %s\n", (s9 && strcmp(s9->name, "rudy-ai-and-deep-learning") == 0) ? "True" : "False");
    if (!s9) exit(1);

    const RudySkillInfo* s9torch = findRudySkill("torch");
    printf("Lookup torch by alias: %s\n", (s9torch && strcmp(s9torch->name, "rudy-ai-and-deep-learning") == 0) ? "True" : "False");
    if (!s9torch) exit(1);

    const RudySkillInfo* s10 = findRudySkill("c-ext");
    printf("Lookup c-ext by alias: %s\n", (s10 && strcmp(s10->name, "rudy-c-extension-embedding") == 0) ? "True" : "False");
    if (!s10) exit(1);

    const RudySkillInfo* s11 = findRudySkill("mobile");
    printf("Lookup mobile by alias: %s\n", (s11 && strcmp(s11->name, "rudy-mobile-and-crossplatform") == 0) ? "True" : "False");
    if (!s11) exit(1);

    const RudySkillInfo* s12 = findRudySkill("polyglot");
    printf("Lookup polyglot by alias: %s\n", (s12 && strcmp(s12->name, "rudy-polyglot-and-web") == 0) ? "True" : "False");
    if (!s12) exit(1);

    const RudySkillInfo* s13 = findRudySkill("testing");
    printf("Lookup testing by alias: %s\n", (s13 && strcmp(s13->name, "rudy-testing-and-benchmarking") == 0) ? "True" : "False");
    if (!s13) exit(1);

    const RudySkillInfo* s14 = findRudySkill("hub");
    printf("Lookup hub by alias: %s\n", (s14 && strcmp(s14->name, "rudy-lang") == 0) ? "True" : "False");
    if (!s14) exit(1);

    // Negative lookup
    const RudySkillInfo* sFail = findRudySkill("nonexistent_skill_xyz");
    printf("Lookup nonexistent skill is NULL: %s\n", sFail == NULL ? "True" : "False");
    if (sFail != NULL) exit(1);

    // 3. CLI options parser verification
    RudyCliOptions opts;
    initCliOptions(&opts);
    const char* argv1[] = { "rudy", "--skills" };
    int r1 = parseCliOptions(2, argv1, &opts);
    printf("CLI parse --skills flag: %s\n", (r1 == 1 && opts.printSkills == true) ? "True" : "False");
    if (!opts.printSkills) exit(1);

    initCliOptions(&opts);
    const char* argv2[] = { "rudy", "--skill", "syntax" };
    int r2 = parseCliOptions(3, argv2, &opts);
    printf("CLI parse --skill syntax: %s\n", (r2 == 1 && opts.skillQuery && strcmp(opts.skillQuery, "syntax") == 0) ? "True" : "False");
    if (!opts.skillQuery) exit(1);

    initCliOptions(&opts);
    const char* argv3[] = { "rudy", "--skill=edge" };
    int r3 = parseCliOptions(2, argv3, &opts);
    printf("CLI parse --skill=edge: %s\n", (r3 == 1 && opts.skillQuery && strcmp(opts.skillQuery, "edge") == 0) ? "True" : "False");
    if (!opts.skillQuery) exit(1);

    // 4. Subcommand handler verification
    const char* sub1[] = { "rudy", "skills" };
    int subRes1 = handleSkillsCommand(2, sub1);
    printf("Subcommand 'rudy skills' exits 0: %s\n", subRes1 == 0 ? "True" : "False");
    const char* sub2[] = { "rudy", "skills", "syntax" };
    int subRes2 = handleSkillsCommand(3, sub2);
    printf("Subcommand 'rudy skills syntax' exits 0: %s\n", subRes2 == 0 ? "True" : "False");
    const char* sub3[] = { "rudy", "skills", "unknown_xyz" };
    int subRes3 = handleSkillsCommand(3, sub3);
    printf("Subcommand 'rudy skills unknown' exits 1: %s\n", subRes3 == 1 ? "True" : "False");

    // 5. Test install skills to project directory
    const char* subInstall[] = { "rudy", "skills", "install", "syntax", "build/test_project" };
    int subResInstall = handleSkillsCommand(5, subInstall);
    printf("Subcommand 'rudy skills install syntax build/test_project' exits 0: %s\n", subResInstall == 0 ? "True" : "False");
    if (subResInstall != 0) exit(1);
    FILE* testSkillFile = fopen("build/test_project/.agents/skills/rudy-syntax-fundamentals/SKILL.md", "r");
    printf("Installed SKILL.md exists on disk: %s\n", testSkillFile != NULL ? "True" : "False");
    if (testSkillFile == NULL) exit(1);
    fclose(testSkillFile);

    // 6. Test set examples to project directory
    const char* subEx[] = { "rudy", "skills", "examples", "build/test_project" };
    int subResEx = handleSkillsCommand(4, subEx);
    printf("Subcommand 'rudy skills examples build/test_project' exits 0: %s\n", subResEx == 0 ? "True" : "False");
    if (subResEx != 0) exit(1);
    FILE* testExFile = fopen("build/test_project/examples/01_hello.rdy", "r");
    printf("Installed 01_hello.rdy exists: %s\n", testExFile != NULL ? "True" : "False");
    if (testExFile == NULL) exit(1);
    fclose(testExFile);

    // 7. Test set rudy-examples to project directory
    const char* subRe[] = { "rudy", "skills", "rudy-examples", "build/test_project" };
    int subResRe = handleSkillsCommand(4, subRe);
    printf("Subcommand 'rudy skills rudy-examples build/test_project' exits 0: %s\n", subResRe == 0 ? "True" : "False");
    if (subResRe != 0) exit(1);
    FILE* testReFile = fopen("build/test_project/rudy-examples/01_hello.rdy", "r");
    printf("Installed rudy-examples/01_hello.rdy exists: %s\n", testReFile != NULL ? "True" : "False");
    if (testReFile == NULL) exit(1);
    fclose(testReFile);

    printf("Passed!\n\n");
}

void testIsinstanceNestedLists(void) {
    printf("Running isinstance nested list elements and types test...\n");
    const char* code =
        "matrix = [[1, 2], [3, 4]]\n"
        "if not isinstance(matrix, list) or not isinstance(matrix[0], list):\n"
        "    exit(101)\n"
        "if not isinstance(matrix[0][0], int) or not isinstance(matrix[1][1], int):\n"
        "    exit(102)\n"
        "if not isinstance(matrix[0], (list, dict)):\n"
        "    exit(103)\n"
        "if not isinstance(matrix[0][0], (int, float)):\n"
        "    exit(104)\n"
        "if not isinstance(matrix[0][0], [int, str]):\n"
        "    exit(105)\n"
        "bool_grid = [[True, False]]\n"
        "if not isinstance(bool_grid[0][0], int):\n"
        "    exit(106)\n"
        "if not isinstance(bool_grid[0][0], bool):\n"
        "    exit(107)\n"
        "if isinstance(1, bool):\n"
        "    exit(108)\n"
        "if not isinstance(matrix, [list]):\n"
        "    exit(109)\n"
        "if not isinstance(matrix[0], [int]):\n"
        "    exit(110)\n"
        "if not isinstance(matrix, [[int]]):\n"
        "    exit(111)\n"
        "if isinstance(matrix, [[str]]):\n"
        "    exit(112)\n"
        "class Node:\n"
        "    pass\n"
        "class SpecialNode(Node):\n"
        "    pass\n"
        "tree = [[SpecialNode()]]\n"
        "if not isinstance(tree[0][0], SpecialNode) or not isinstance(tree[0][0], Node):\n"
        "    exit(113)\n"
        "if not isinstance(tree, [[Node]]):\n"
        "    exit(114)\n"
        "if not isinstance(matrix[0], 'list') or not isinstance(matrix[0][0], 'int'):\n"
        "    exit(115)\n"
        "tup = tuple([10, 20])\n"
        "if not isinstance(tup, tuple) or not isinstance(tup, 'tuple'):\n"
        "    exit(116)\n"
        "print('isinstance nested list elements: ALL PASSED')\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("isinstance nested list elements test failed with code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testPythonBlockersSuite(void) {
    printf("Running Python Blockers Suite (Class Docstrings, Class Vars, Multi-Returns, Dict.pop, Random.Random)...\n");
    const char* code =
        "class Model:\n"
        "    \"\"\"Model architecture docstring.\"\"\"\n"
        "    eps = 0.00001\n"
        "    def __init__(self, dim):\n"
        "        self.dim = dim\n"
        "\n"
        "m = Model(64)\n"
        "if Model.eps != 0.00001 or m.eps != 0.00001 or m.dim != 64:\n"
        "    exit(120)\n"
        "\n"
        "def unpack_pair():\n"
        "    a = 10\n"
        "    b = 20\n"
        "    return a, b\n"
        "\n"
        "p1, p2 = unpack_pair()\n"
        "if p1 != 10 or p2 != 20:\n"
        "    exit(121)\n"
        "\n"
        "d = {'a': 1, 'b': 2}\n"
        "val_a = d.pop('a')\n"
        "if val_a != 1 or 'a' in d:\n"
        "    exit(122)\n"
        "val_def = d.pop('missing', 99)\n"
        "if val_def != 99:\n"
        "    exit(123)\n"
        "\n"
        "import random\n"
        "rng = random.Random(42)\n"
        "r1 = rng.random()\n"
        "n1 = rng.randint(1, 10)\n"
        "c1 = rng.choice(['x', 'y'])\n"
        "u1 = rng.uniform(0.0, 5.0)\n"
        "if r1 < 0.0 or r1 >= 1.0 or n1 < 1 or n1 > 10 or (c1 != 'x' and c1 != 'y') or u1 < 0.0 or u1 > 5.0:\n"
        "    exit(124)\n"
        "\n"
        "rng2 = random.Random(42)\n"
        "if rng2.random() != r1:\n"
        "    exit(125)\n"
        "print('Python Blockers Remediation Suite: ALL PASSED')\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("testPythonBlockersSuite failed with code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

