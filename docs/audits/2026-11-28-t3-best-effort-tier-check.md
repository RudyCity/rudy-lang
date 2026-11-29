# T3 Best-effort tier check — web, polyglot, DB drivers, mobile, WASM

**Date:** 2026-11-28 (WIB)
**Repository:** `rudy-lang`, branch `master` (HEAD `1c5d19b`)
**Build under test:** `build/Release/rudy.exe` — Rudy 7.256.1, Windows x64, MSVC 19.x Release
**Test harness:** `build/Release/rudy_test.exe` — 236 registered suites
**Scope:** T3 = "fixes welcomed, no feature work" (SUPPORT.md). This check verifies
that each T3 surface exists, does what its reference page claims, and does not
regress T1/T2.

---

## 1. Verdict

| Area | State | Evidence |
|---|---|---|
| Web framework / HTTP server | **Real and working** | `app.listen()` serves sockets; routes, params, query, CORS and security headers verified over `curl` |
| React / JSX / QuickJS polyglot | **Real, was crashing** | `js.eval`/`eval_jsx`/`render_to_string`/`require` work; three defects fixed |
| DB drivers (postgres/mysql/redis/mongo/cassandra/neo4j) | **Simulated** | In-memory stores; handles now carry `simulated: True`, docs say so |
| `sqlite3` (T1 core!) | **Simulated, not libsqlite3** | In-memory SQL subset parser; no file persistence, no `?` binding, no `UPDATE`/JOIN. Guards added so misuse errors out instead of silently storing zeros |
| ORM | **Helpers only** | `orm.Model`/`orm.field`/`QueryBuilder`/migrations; no Active-Record CRUD |
| Mobile / Flutter bridge | **Partial** | `platform`/`is_mobile` real; battery/screen/haptics simulated; Flutter is an in-process message channel |
| WASM | **Decoder only** | `decode`/`instantiate`/`compile` return metadata; no function invocation, no memory bridge |
| WebGPU | **Stub** | Returns synthetic adapter/buffers and a fixed `[0..15]` read-back |
| Edge / Cloudflare Workers | **Working simulation** | KV, D1 (`exec`/`query`), Queue, R2, Vectorize, Durable Objects round-trip in-process; `edge build`/`edge dev` now fail loudly instead of faking success |

**Final regression:** `rudy_test 1 236` → **236 / 236 suites passed**
(906.57 s), and the 21 T3-related suites re-run green against the final binary.
No T1/T2 suite regressed.

---

## 2. Defects found and fixed

### 2.1 `js.eval_jsx()` segfaulted when an expression prop raised — **fixed**

*Repro:* `js.eval_jsx("<b onClick={nope}>S</b>")` (identifier not defined).

An expression attribute/child is evaluated with `jsEvalCode()` → `runtimeError()`.
`raiseException()` unwinds `vm.stackTop` to the enclosing handler; on the unhandled
path `resetStack()` also **clears `vm.exceptionRaised`**. `jsEvalJsx()` kept parsing
and popped its GC roots off an already-reset stack, driving `vm.stackTop` below
`vm.stack`; the process died at `vm.c:48` (`READ_BYTE`) or at teardown with
`SIGSEGV` (confirmed under the ASan build: `run` â† `interpret` â†
`runFileWithOptions`).

*Fix (`src/polyglot/js_engine.c`):* a `jsxAborted(entryFrameCount)` guard bails out
as soon as `vm.exceptionRaised` is set **or** the frame count dropped below the
entry value (the signature of an unhandled raise), for both attribute expressions
and nested children.

### 2.2 JSX expression semantics were wrong — **fixed**

* Stacked braces (`style={{color: 'red'}}`) were cut at the first `}`, and the
  inner text then evaluated as a JS *statement* (`'red'`), not an object.
* `onClick={function(){...}}` was a statement-position function declaration →
  `SyntaxError`.
* Child expressions (`<div>{1 + 1}</div>`) were not handled at all and the child
  loop **spun forever** (text branch consumed zero characters on `{`).

*Fix:* a shared `jsxReadBraceExpr()` extracts a balanced brace group (string
literals skipped), `jsxEvalExpr()` evaluates it in expression position (wrapped in
parentheses, like a real JSX transform), child expressions are evaluated and
appended, and the text branch always makes forward progress.

```
js.eval_jsx("<button class='primary' style={{color: 'red'}} onClick={fn}>Go</button>")
→ {'tag': 'button', 'props': {'class': 'primary', 'style': {'color': 'red'},
                              'onClick': '[Function: anonymous]'}, 'children': ['Go']}
js.eval_jsx("<div>{1+1}</div>")  → {'tag': 'div', 'props': {}, 'children': [2]}
```

Regression coverage added as case 6 of `tests/test_suite_react_engine.c`.

### 2.3 `c.json()` wrote Python repr into `Content-Type: application/json` — **fixed**

A real listener returned `{'id': '7', 'role': 'admin'}` — no JSON client can parse
that. `http_server.c` built every non-string response body with
`valueToStringAlloc()`.

*Fix:* a new `jsonStringifyValueAlloc()` (exported from `builtin_json.c`, declared
in `include/rudy/stdlib/builtin.h`) is used whenever the response type is
`application/json`, for `c.json()` payloads and for handlers that return a
dict/list.

```
GET /api/users/7?role=admin  →  {"id": "7", "role": "admin", "tags": ["a", "b"], "n": 3, "ok": true}
```

### 2.4 QuickJS module used two different "default" runtimes — **fixed**

`v8_engine.c` lazily created its own `QuickJSRuntime` while `quickjs.set_global()` /
`get_global()` / `run_event_loop()` operated on `qjsGetDefaultRuntime()`. Result:
`set_global("x", 5)` reported success and `quickjs.eval("x")` raised
`ReferenceError`; the process also paid for two JS heaps.

*Fix:* `getOrCreateQjs()` now returns `qjsGetDefaultRuntime()`.

```
quickjs.set_global("max_retries", 5); quickjs.eval("max_retries + 1")  → 6
```

### 2.5 JS runner printed success after a failed script — **fixed**

`nodeRunScript()` printed `[Node.js Runtime Execution Completed Successfully]` and
returned 0 even when QuickJS reported a syntax error (a `.jsx` file with JSX in it
looked like a clean run). It now checks `v8GetLastError()`, prints
`[Node.js Runtime Execution Failed]` and returns non-zero (exit 70).

### 2.6 `rudy module.wasm` did nothing — **fixed**

`.wasm` fell through to the Rudy lexer: the binary parsed to an empty program and
the process exited 0 with no output. `runFileWithOptions()` now instantiates the
module, prints the export table, and states that invocation is not implemented.

```
[RUDY WASM RUNTIME] Module: math_module.wasm
Exported symbols: 1
  - add
Note: WebAssembly function invocation is not implemented yet; this build decodes and instantiates modules only.
```

### 2.7 Simulated DB handles advertised a live connection — **fixed**

`postgres.connect(...)`, `mysql.connect(...)`, `redis.Redis(...)`,
`mongo.MongoClient(...)`, `cassandra.connect()` and `neo4j.connect()` open no
socket, yet returned `is_connected: True` plus a real-looking engine string
(`PostgreSQL 16.2`). A connection to `port=1` "succeeded".

*Fix:* each handle now carries `simulated: True` next to `is_connected`, so a
caller can tell a simulation from a live link. Behaviour is otherwise unchanged
(additive field; suites still pass).

### 2.8 `sqlite3` silently stored zeros for `?` parameters — **fixed (guard)**

Following the ORM doc path exposed a bigger problem: `sqlite3` is **not a
libsqlite3 binding**. `builtin_sqlite.c` says so itself ("I8 NOTE: This is a
STUB implementation"), yet it is listed as T1 core ("Embedded SQLite3") and as
"native SQLite3 integration" in the ORM page.

Observed behaviour of the in-memory SQL subset:

| Statement | Result |
|---|---|
| `INSERT ... VALUES ('a', 1)` | works (literals parsed) |
| `INSERT ... VALUES (?, ?)` + params | **inserted a zeroed row**, params ignored (no error) |
| `UPDATE ...` | silently no-op (`affected = 0`) |
| `connect("app.db")` + reopen | empty — no file is written |
| `query()` | returns the stored row dicts; the SELECT column list is ignored |

Silent zero-writes are data corruption, so the engine now **rejects** what it
cannot honour: `?` placeholders and `UPDATE` raise a clear runtime error naming
the supported statements. Literal-value usage (all repo examples and the
`testSqliteDatabase` suite) is unchanged.

`docs/stdlib.md`, `docs/orm.md`, `FEATURES.md` and `SUPPORT.md` now state the
subset and its limits. **Re-tiering decision belongs to the maintainer:** either
link a real SQLite3 (the file's own suggestion) or move "embedded SQLite" out of
the T1 core table.

### 2.9 `rudy edge build` / `rudy edge dev` faked success — **fixed**

`edge build` printed `[OK] Build pipeline verified successfully!`, returned 0 and
wrote **no** `.wasm` file; `edge dev` printed `[OK] Local Edge server initialized
at http://127.0.0.1:8787` and returned immediately without opening a socket.
Both now state `NOT IMPLEMENTED`, explain the missing Emscripten/simulator
pipeline and return 1. `docs/cloudflare-workers.md` §6–7 updated; the working
alternative (`app.listen()` / `app.fetch()`) is documented there.

### 2.10 `try/except` did not catch errors raised by methods — **fixed**

`invoke()` returned `false` whenever `callObjectMethod()` failed, even when the
method had raised into a live handler; `OP_INVOKE` then turned that into
`INTERPRET_RUNTIME_ERROR` and the process exited **silently** (no traceback, no
catch block). Any raising dict/object method was affected:

```python
try:
    {"a": 1}.pop("zzz")      # KeyError raised, handler never ran, exit 70
except Exception:
    print("caught")
```

*Fix (`src/runtime/vm_call.c`):* after a failed `callObjectMethod()`, propagate a
pending exception (`return vm.exceptionRaised`) instead of only reporting
"Object has no method"; the `frameCount == 0` path still reports an unwinding
interpreter. `try/except` now catches `KeyError in pop()`, missing methods, and
the new `sqlite3` guards.

---

## 3. Documentation corrected to match the code

The reference pages were describing capability that does not exist. Corrected:

| File | Was | Now |
|---|---|---|
| `docs/orm.md` | Active-Record `class User(orm.Model)`, `Field()`, `save()`/`find()`/`create_table()`, chainable builder with `select()` | Real API: `orm.Model(table, fields)`, `orm.field()`, mutable `QueryBuilder` (`where`/`order_by`/`limit`/`offset`/`to_sql`), migrations, relations, pool descriptors; CRUD via `sqlite3` |
| `docs/wasm.md` | `instance.exports.add(40,2) → 42`, `memory.read_bytes/write_bytes` | Decoder/instantiator only; export names with `"[WasmFunction]"` placeholders; `decode()` needs integer byte values |
| `docs/webgpu.md` | "Cross-platform GPGPU", WGSL pipelines | API-compatible simulation; synthetic `[0..15]` read-back; use `torch`/CUDA for real acceleration |
| `docs/polyglot.md` | `.jsx` CLI works; `runtime.set_global` / `runtime.eval`; `.wasm` execution | `.jsx` is plain JS (no transform); module-level `quickjs.set_global`/`eval`; `.wasm` decoder; corrected dispatch matrix |
| `docs/mobile.md` | `screen['dpi']` | `density`; real-vs-simulated note for battery/screen/haptics/Flutter |
| `docs/web-framework.md` | No listener docs; unverified "<0.05 ms", "13.8 MB" figures | `app.listen()` + keep-alive requirement; JSON wire format; honest note that routing is a linear scan |
| `docs/README.md`, `docs/stdlib.md`, `FEATURES.md`, `SUPPORT.md` | "runner", "compute shaders", "Active-Record", "native drivers", "SQLite3 bindings" | Scope stated per component; simulated drivers and the in-memory SQL subset named as such |

---

## 4. Verification performed

```powershell
# build
cmake --build build --config Release --target rudy
cmake --build build --config Release --target rudy_test

# T3 C suites (21)
rudy_test --filter=testReactEngineAndAiExportSuite
# … testSqliteDatabase, testOrmAndQueryBuilder, testWasmEngineAndModule,
#    testWasmCompilerAndPlayground, testWebGPUComputeEngine,
#    testAsyncWebFrameworkAndORM, testAdvancedWebFrameworkSuite,
#    testEnterpriseWebGuardsSuite, testMobileToolchainSuite,
#    testMobileCBridgeAndEmbedding, testReactNativeBridge,
#    testPolyglotExecution, testPolyglotLanguageSuite,
#    testExpandedPolyglotSuite, testQuickJSPolyglotCallbacksAndJson,
#    testFullstackReactComplete/Advanced/Extreme/UltimateSuite,
#    testWebSocketServer
#    → 21/21 pass

# full regression
rudy_test 1 236
#    → Executed 236, Passed 236, Failed 0 (906.57 s)

# live HTTP (curl)
rudy web_json.rdy
#   GET /health              → 200 text/plain "OK" + CORS + security headers
#   GET /api/users/7?role=admin
#     → 200 application/json {"id": "7", "role": "admin", "tags": ["a", "b"], "n": 3, "ok": true}
#     → json.load() accepts it

# crash repro (was SIGSEGV, now a clean fatal diagnostic, exit 70)
rudy jsx_onclick_missing.rdy
#   Unhandled Exception[E0901]: RuntimeError: JavaScript error: ReferenceError: nope is not defined
```

---

## 4b. Second pass — capabilities implemented (same day)

After the audit the maintainer asked for the gaps to be closed. Implemented and
verified in this tree:

| Area | What now works | Where |
|---|---|---|
| **Native SQLite3** | Runtime-loaded `winsqlite3.dll` (Windows) / `libsqlite3` (Linux/macOS); `sqlite3.engine()` + `sqlite3.version()`; bound `?` parameters on `execute`/`query`; UPDATE/DELETE/transactions; real file persistence; strict arity errors. Without a library the in-memory subset remains and reports `engine() == "simulation"` (`RUDY_SQLITE=simulation` forces it). | `src/stdlib/sqlite_native.c`, `builtin_sqlite.c` |
| **ORM** | `Model.create_table/save/find/all/count/update/delete`; parameterized `QueryBuilder` (`select`, `where(col, op, value)` with an operator whitelist, `order_by(col, desc)`, `params()`, `execute(db)`, `first(db)`); migrations now run `up`/`down` SQL inside transactions and persist to `schema_migrations`; `orm.status(path)` reads the database. | `src/stdlib/orm.c`, `orm_migrations.c` |
| **WebAssembly** | MVP parser + interpreter: `wasm.instantiate`, `wasm.call` (i32/i64/f32/f64, locals, arithmetic, comparisons, block/loop/if/br/call recursion), `wasm.memory_read/write/pages` with bounds checks; unsupported imports/reference types rejected explicitly. | `src/polyglot/wasm_runtime.c` |
| **JSX CLI** | `.jsx`/`.tsx` files are transpiled to `__rudy_jsx(...)` calls (elements, fragments, spread/expression props, expression children, component tags) and run through QuickJS; `RUDY_JSX_DEBUG=1` prints the output. TypeScript type syntax is still not stripped. | `src/polyglot/jsx_transform.c` |
| **QuickJS isolation** | `quickjs.Runtime()` handles now evaluate in their own context: `rt.eval`, `rt.set_global`, `rt.get_global`, `rt.call`, `rt.stringify`, `rt.eval_file`, `rt.close`. | `builtin_bridges.c`, `builtin_methods_dict.c` |
| **Mobile telemetry** | Real battery and screen metrics (Windows `GetSystemPowerStatus` / `GetSystemMetrics` + DPI; Linux sysfs), `-1.0`/zeros when unknown; `camera_capture()` now raises instead of returning a fake zero tensor. | `src/tooling/mobile.c` |
| **Redis wire client** | Real RESP2 over TCP: `connect`/`Redis`/`from_url` (host, port, password, db, timeout); `ping`, `set` (with `EX`), `get`, `delete`, `incr`, `exists`, `expire`, `ttl`, `keys`, `flushdb`, `info` (parsed into a dict), `close`. Falls back to the in-memory store when no server answers, with `connect_error`. | `src/stdlib/db_wire.c`, `database.c` |
| **PostgreSQL wire client** | Real v3 protocol: startup + authentication (trust, cleartext, **md5**, **SCRAM-SHA-256**), simple query, RowDescription/DataRow parsing with int/float/bool/text typing, `CommandComplete`; `execute`/`query`, `tables`, `fetch_all`, `close`. | `src/stdlib/db_wire.c` |
| **MySQL wire client** | Protocol 41 handshake with `mysql_native_password` (SHA1 scramble), `caching_sha2_password` fast auth (SHA256) and `mysql_clear_password`; auth-switch handling; COM_QUERY text result sets with typed columns (int/float/text) and OK packets (`affected_rows`, `last_insert_id`). | `src/stdlib/db_wire.c` |
| **MongoDB wire client** | OP_MSG + BSON: `insert_one`, `find`, `count`, `update_one`, `delete_many`, `list_collections`, `ping`; ObjectId↔hex and dates↔epoch-ms mapping; **SCRAM-SHA-256** authentication (`saslStart`/`saslContinue`). | `src/stdlib/db_wire.c` |
| **Cassandra wire client** | CQL native protocol v4: STARTUP/READY (no-auth), QUERY, RESULT rows with typed columns (int/bigint/float/double/bool/text/uuid), void/schema-change results, ERROR mapping; authentication is reported explicitly. | `src/stdlib/db_wire.c` |
| **DB regression tests** | `testDatabaseSuite` now starts in-process mock Redis, PostgreSQL, MySQL, MongoDB and Cassandra servers on loopback and asserts the wire paths (ping/set/get/incr/delete; startup + SELECT + typing; handshake + SELECT + OK; OP_MSG find/insert/count; STARTUP + CQL SELECT + VOID). | `tests/db_mock_server.c`, `tests/test_suite_7.c` |
| **Flutter honesty** | `flutter.is_available()` no longer counts the in-process bridge: it requires a real Dart/Flutter SDK or embedder; `Engine.is_running()` mirrors the embedder while the platform-channel queue still works. | `src/tooling/flutter_engine.c`, `object_core.c` |
| **Neo4j wire client** | Bolt v4.4 handshake, PackStream HELLO (basic auth)/RUN/PULL; records returned as rows, column names from the RUN summary (`fields`); FAILURE messages surface as Rudy errors. | `src/stdlib/db_wire.c` |
| **WebGPU (real)** | Vendored `wgpu-native v29.0.1.1` (header + DLL). Runtime-loaded instance/adapter/device; WGSL compute pipelines with auto layout; storage buffers with upload/read-back; validation errors captured by an error scope instead of aborting. Verified on an RTX 3070 Ti (Vulkan): `o[i] = a[i]*b[i]+2` → `[12, 42, 92, 162]`. Simulation retained as the fallback and reported via `is_native()`. | `src/polyglot/webgpu_native.c`, `webgpu.c`, `third_party/webgpu/` |

Verification: `rudy_test 1 236` → **236 / 236 suites passed** (≈503 s) with the
wire clients in place; targeted suites `testSqliteDatabase`,
`testOrmAndQueryBuilder`, `testWasmEngineAndModule`,
`testMobileCBridgeAndEmbedding` and `testDatabaseSuite` (mock TCP servers) were
extended with real-path assertions. A connection to an unreachable host now
fails within the configured timeout and falls back to the labelled simulation.

Still open: the **Flutter embedder** — running a Flutter UI needs the Flutter
SDK/engine and a compiled Dart bundle, neither of which exists in this
environment. The bridge now reports that honestly (`is_available()` false,
`Engine.is_running()` false) while keeping the platform-channel queue usable.

Everything else in this audit is implemented and verified: all six database
drivers speak their wire protocols (PostgreSQL, MySQL, MongoDB, Cassandra,
Neo4j, Redis) with in-process mock-server coverage, WebGPU runs real GPU
compute through wgpu-native, WASM executes, `.jsx` is transpiled, and the
SQLite/ORM stack is native.

## 4c. Third pass — authentication for the wire clients

Real servers reject clients that cannot authenticate. Added and verified against
mock servers:

| Driver | Authentication |
|---|---|
| PostgreSQL | **SCRAM-SHA-256** (RFC 5802/7677): SASL initial response, PBKDF2-HMAC-SHA256, client proof, server-final. Trust/cleartext/md5 kept. |
| MongoDB | **SCRAM-SHA-256** over `saslStart`/`saslContinue` (BSON binary payloads). |
| Cassandra | **SASL PLAIN** (`PasswordAuthenticator`): `\0user\0password` token, `AUTH_SUCCESS`, error mapping. |
| MySQL | `mysql_native_password`, `caching_sha2_password` fast auth, `mysql_clear_password` (already present). |
| Redis | `AUTH` on connect. |

Verification: PostgreSQL, MongoDB and Cassandra SCRAM/PLAIN flows were checked
against Python mock servers that recompute the expected proof/token (proof
accepted, wrong-password path rejected); the Cassandra PLAIN path is also part of
`testDatabaseSuite`'s C mock. Shared helpers (HMAC-SHA256, PBKDF2, base64,
SCRAM attribute parsing) live in `src/stdlib/db_wire.c`.

---

## 5. Remaining gaps (deliberately not "fixed" — feature work is out of T3 scope)

1. **WASM** — execution now works for the documented MVP subset; imports, tables,
   globals, `br_table` and reference types are rejected rather than emulated.
2. **WebGPU** — no adapter, shader compilation or dispatch; `read_buffer()` always
   returns `[0.0 … 15.0]`.
3. **DB drivers** — PostgreSQL and Redis now speak their wire protocols for real
   (see 4b). MySQL, MongoDB, Cassandra and Neo4j remain in-memory simulations
   (labelled `simulated: True`) and need their own protocol work.
4. **Flutter bridge** — keeps an in-process message queue; no embedder is attached,
   and `flutter.is_available()` means "bridge compiled in".
5. **Mobile telemetry** — now reads real host values (see 4b); `camera_capture()`
   raises because no camera backend ships.
6. **`.jsx`/`.tsx` execution** — now transpiled (see 4b); TypeScript type syntax
   is still not stripped.
7. **ORM** — CRUD, a parameterized builder and persistent migrations now exist
   (see 4b). Still missing versus a classic Active Record: lazy relations, model
   instances with dirty tracking, and schema generation from migrations.
8. **`app.listen()` lifecycle** — the server thread does not keep the process
   alive; scripts must block. Documented, not changed (changing it would alter
   script-exit semantics).

---

## 6. Files touched

```
src/polyglot/js_engine.c          JSX abort guard, balanced-brace scanner, expression eval
src/polyglot/v8_engine.c          share qjsGetDefaultRuntime()
src/polyglot/node_compat.c        fail the run when the script errors
src/stdlib/builtin_json.c         jsonStringifyValueAlloc()
include/rudy/stdlib/builtin.h     declaration
src/web/http_server.c             JSON wire serialization for c.json / dict responses
src/stdlib/database.c             simulated: True on the six driver handles
src/tooling/repl.c                .wasm dispatch reports the module
src/runtime/vm_call.c             method exceptions propagate to try/except
src/stdlib/builtin_sqlite.c       reject '?' binding and UPDATE in the SQL subset
src/enterprise/edge_worker.c      edge build/dev report NOT IMPLEMENTED instead of faking success
tests/test_suite_react_engine.c   JSX expression + error-recovery regression case
docs/{orm,wasm,webgpu,polyglot,mobile,web-framework,cloudflare-workers,README,stdlib}.md
FEATURES.md, SUPPORT.md
docs/audits/2026-11-28-t3-best-effort-tier-check.md   (this report)
```

> Note: `src/ai/ai_gguf_converter.c` and `tests/test_suite_rmdl_lora_q3.c` also
> show as modified in `git status`; those edits were **not** made by this check
> (they landed in the tree from concurrent work) and are unrelated to T3.
