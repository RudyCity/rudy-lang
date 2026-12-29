# ORM & Query Builder (`import orm`)

The `orm` module is a **schema/CRUD helper layer** over the `sqlite3` module. It
builds DDL, executes CRUD with bound parameters, assembles parameterized
`SELECT` statements and runs real migrations against a database file.

> **Support tier:** T3 Best-effort — see [SUPPORT.md](../SUPPORT.md).
>
> **Engine note:** CRUD and migrations need the native SQLite engine (loaded at
> runtime from `winsqlite3.dll` on Windows or `libsqlite3` on Linux/macOS).
> `sqlite3.engine()` reports `"native"` or `"simulation"`; on hosts without a
> SQLite library only the in-memory subset exists and these helpers raise.

---

## ⚡ API

| Call | Returns | Purpose |
|---|---|---|
| `orm.Model(table, fields)` | dict | Model descriptor (`schema_sql`, `query`, and the CRUD methods below) |
| `orm.field(type, primary_key=False, nullable=True)` | dict | Column descriptor |
| `Model.schema_sql()` | str | `CREATE TABLE IF NOT EXISTS …` |
| `Model.create_table(db)` | int | Runs the DDL |
| `Model.save(db, {col: value})` | int | INSERT with bound parameters; returns the new rowid |
| `Model.find(db, pk)` | dict \| None | SELECT by primary key |
| `Model.all(db)` | list | SELECT * |
| `Model.count(db)` | int | SELECT COUNT(*) |
| `Model.update(db, pk, {col: value})` | int | UPDATE by primary key; returns affected rows |
| `Model.delete(db, pk)` | int | DELETE by primary key |
| `Model.query()` | QueryBuilder | Builder scoped to the table |
| `orm.QueryBuilder(table)` | dict | Builder: `select`, `where`, `order_by`, `limit`, `offset`, `to_sql`, `params`, `execute`, `first` |
| `orm.migration(id, name, up_sql, down_sql)` | bool | Register a migration |
| `orm.migrate(db_path)` | int | Apply pending migrations (real transactions) |
| `orm.rollback(db_path)` | bool | Roll back the last applied migration |
| `orm.status([db_path])` | list | Migration records (`id`, `name`, `applied`, and `applied_at` when read from a database) |
| `orm.has_many(model, foreign_key)` / `orm.belongs_to(...)` | dict | Relation descriptors |
| `orm.pool(host, port, max_connections)` | dict | Pool **descriptor** only (`status: descriptor`, `simulated: True`, `real_pool: False`); see §7 for the real pool |

The primary key is the first field declared with `primary_key=True`
(default: `id`).

---

## 📦 1. Define a model and create the table

```python
import orm
import sqlite3

User = orm.Model("users", {
    "id":    orm.field("INTEGER", True),
    "name":  orm.field("TEXT"),
    "email": orm.field("TEXT"),
    "age":   orm.field("INTEGER"),
})

db = sqlite3.connect("app.db")      # persists to a real file (native engine)
User.create_table(db)
print(User.schema_sql())
# CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, name TEXT, ...)
```

---

### Explicit native read-only snapshot

```python
import sqlite3
import db

sq = sqlite3.connect_readonly("existing_snapshot.db")
db.begin(sq)
rows = sq.query("SELECT request_count FROM daily_counts WHERE utc_day = ?", ["2020-02-29"])
db.rollback(sq)
sq.close()
```

`sqlite3.connect_readonly(path)` requires an existing ordinary filesystem
database path and actual native SQLite; it raises if the file/capability is
unavailable (including explicitly requested simulation). It does not create
files or fall back to the in-memory subset. Special in-memory databases and URI
strings are outside this API's contract. It uses SQLite's
[explicit READONLY open mode](https://www.sqlite.org/c3ref/open.html) and
verifies [the main database is read-only](https://www.sqlite.org/c3ref/db_readonly.html).
The initial connection-local `query_only` setting is also enabled and verified.
It is intended for a closed, isolated database snapshot with no concurrent
writer, such as a fictional aggregate fixture. The example uses trusted
read-only SQL, not an arbitrary-SQL sandbox. This is not authorization,
authenticated provenance, a guarantee against other processes writing, a
no-sidecar claim for all SQLite journal modes, or crash/concurrency durability
certification. Existing `sqlite3.connect`, connection pools and migrations
retain their previous semantics.

---

## 📦 2. CRUD with bound parameters

```python
uid = User.save(db, {"name": "alice", "email": "alice@example.com", "age": 25})
print(uid)                          # 1

print(User.find(db, 1))             # {'id': 1, 'name': 'alice', ...}
print(User.count(db))               # 1

User.update(db, 1, {"age": 26})     # returns affected rows
User.delete(db, 2)
for row in User.all(db):
    print(row)
```

Values are always sent as `?` parameters; column and table names come from the
model definition.

---

## 📦 3. Query builder

```python
qb = (User.query()
        .select(["name", "age"])
        .where("age", ">=", 21)
        .where("age", "<", 65)
        .order_by("age", True)      # True = DESC, or pass "ASC"/"DESC"
        .limit(10)
        .offset(0))

print(qb.to_sql())
# SELECT name, age FROM users WHERE age >= ? AND age < ? ORDER BY age DESC LIMIT 10 OFFSET 0

print(qb.params())                  # [21, 65]
print(qb.execute(db))               # [{'name': 'alice', 'age': 26}, ...]
print(qb.first(db))                 # first row or None
```

`where()` accepts three forms:

| Form | Meaning |
|---|---|
| `where("age >= 21")` | raw SQL condition (no parameters; caller owns safety) |
| `where("age", 21)` | `age = ?` |
| `where("age", ">=", 21)` | `age >= ?` — operator whitelist: `= == != <> < <= > >= LIKE "NOT LIKE" IS IS NOT` |

`qb['where']("raw")['to_sql']()` (subscript form) still works for legacy code.

---

## 📦 4. Migrations (persistent)

```python
import orm

orm.migration(
    "001", "create_users",
    "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);",
    "DROP TABLE users;",
)

print(orm.migrate("app.db"))        # number applied this run
print(orm.status("app.db"))         # [{'id': '001', 'name': 'create_users', 'applied': True}]

print(orm.rollback("app.db"))       # True; runs the down SQL and clears the row
```

State lives in a `schema_migrations` table inside the database, so a second
process applies zero migrations. Each migration runs in its own transaction; a
failing `up` statement rolls back and leaves the record untouched.

`orm.migration()` refuses to truncate: an id over 31 chars, a name over 63
chars, or up/down SQL over 2047 chars raises instead of silently executing a
cut-down statement. `orm.rollback()` raises when the target migration has no
down SQL — it will not report a rollback that undid nothing. `orm.status(path)`
reads `id` and `applied_at` from the database, so the reported state is the
state on disk rather than an in-process guess.

A migration applied by another process still has to be registered in this
process before `orm.rollback()` can run its down SQL: the registry is
memory-only by design, because the down SQL is code, not data.

---

## 📦 5. Relations & pool descriptors

```python
rel_posts = orm.has_many("Post", foreign_key="user_id")
rel_user  = orm.belongs_to("User", foreign_key="user_id")
print(rel_posts["type"], rel_posts["model"])   # has_many Post

pool = orm.pool(host="127.0.0.1", port=5432, max_connections=20)
print(pool["status"], pool["simulated"])       # descriptor True
```

Relations and the `orm.pool` value are **metadata descriptors**: there is no
lazy loading and `orm.pool` does not open a socket (it reports
`status: "descriptor"`, `simulated: True`, `real_pool: False`). For a pool that
really opens and reuses connections see section 7.

---

## 6. Real transactions (`import db`)

`db.begin(conn)` / `db.commit(conn)` / `db.rollback(conn)` run on the live
driver: the native SQLite engine (so `db.execute` and the connection's own
`execute` share the same transaction) or the PostgreSQL/MySQL wire protocol.
Both connection kinds are accepted, and the same methods also exist on
PostgreSQL/MySQL connection handles (`conn.begin()`).

```python
import sqlite3
import pg
import db

sq = sqlite3.connect("app.db")
db.begin(sq)
db.execute(sq, "INSERT INTO users (name) VALUES ('alice')")
db.rollback(sq)                       # nothing persisted
db.begin(sq)
db.execute(sq, "INSERT INTO users (name) VALUES ('bob')")
db.commit(sq)
print(db.in_transaction(sq))          # False

p = pg.connect("postgresql://user:pass@127.0.0.1:5432/appdb")
p.begin()
p.execute("INSERT INTO users (name) VALUES ('carol')")
p.commit()
```

| Call | Returns | Notes |
|---|---|---|
| `db.begin(conn)` | `True` | Raises when the connection is already in a transaction (nested `BEGIN` is rejected, never silently merged) or when the connection is simulated |
| `db.commit(conn)` / `db.rollback(conn)` | `True` | Raise when there is no open transaction |
| `db.in_transaction(conn)` | `bool` | For sqlite handles it reflects transactions opened through `db.begin()` / `db.execute("BEGIN")` in this process |
| `db.savepoint(conn, name)` / `db.rollback_to(conn, name)` / `db.release_savepoint(conn, name)` | `True` | Names must match `[A-Za-z0-9_]{1,32}` |
| `db.execute(conn, sql)` | result dict / rows | `SELECT`-family statements return rows; other statements return `{status: "ok", engine, affected_rows}` |
| `db.query(conn, sql)` | rows | Always the query path |

Transactions are **never faked**. On a host without the native SQLite library,
`sqlite3.connect()` falls back to the in-memory subset (`sqlite3.engine() ==
"simulation"`); `db.begin()` there raises instead of pretending to commit. The
same applies to a simulated PostgreSQL/MySQL connection: the error includes the
driver's `connect_error`.

### `with db.transaction(conn) as tx:`

`db.transaction(conn)` returns a transaction wrapper. `with` calls `__enter__`
(BEGIN) and `__exit__` (COMMIT on a normal exit, ROLLBACK when the body raised).
Nesting a `with db.transaction()` on the same connection is rejected with a
clear error — finish the outer transaction or use `db.savepoint(conn, name)`.

```python
import sqlite3
import db

sq = sqlite3.connect("app.db")

with db.transaction(sq) as tx:
    db.execute(sq, "INSERT INTO users (name) VALUES ('alice')")
# committed here

try:
    with db.transaction(sq) as tx:
        db.execute(sq, "INSERT INTO users (name) VALUES ('bob')")
        raise "boom"                    # rolled back; the exception still propagates
except Exception as e:
    print("rolled back:", e)

with db.transaction(sq) as tx:
    db.execute(sq, "INSERT INTO users (name) VALUES ('carol')")
    tx.commit()                         # commit early; __exit__ then does nothing
```

* `tx.commit()` / `tx.rollback()` end the transaction early; `tx.active` becomes
  `False` and `__exit__` turns into a no-op.
* `tx.in_transaction()` reports whether the wrapper is still active.
* Rudy's `with` protocol calls `__exit__()` with **no arguments** and ignores its
  return value, so the wrapper derives "did the body raise?" from the
  operand-stack depth (the exception path pushes the in-flight exception on top
  of the `OP_TRY` depth). One shape is ambiguous and is resolved by checking
  that the slot under the receiver is still this wrapper (the `as` binding);
  anything unexpected rolls back rather than committing.
* Do not `return`, `break` or `continue` out of a `with db.transaction()` block
  (the `with` codegen would skip `__exit__` and leave the transaction open), and
  do not call `tx.__exit__()` manually — use `tx.commit()` / `tx.rollback()`.

### Simulated PostgreSQL/MySQL connections never invent rows

When no server is reachable, `postgres.connect()` / `mysql.connect()` return a
handle labelled `simulated: True` with a `connect_error`. Statements on that
handle are **not executed** and no longer fabricate rows (the old driver made up
"Enterprise PostgreSQL Node" / account rows). `execute` and `query` return an
explicitly typed result:

```python
conn = postgres.connect("postgresql://localhost:5432/appdb", 200)
print(conn["simulated"])   # True
res = conn.execute("SELECT * FROM users")
print(res["status"])       # "simulated"   (never "success")
print(res["executed"])     # False
print(res["rows"])         # []
print(res["error"])        # "PostgreSQL (simulated): statement NOT executed — … (connect_error: …)"
```

`tables()`, `fetch_all()` and `show_tables()` on a simulated connection raise
instead of returning an empty (indistinguishable) or invented list. The
connection-less module helpers `postgres.execute(sql)` / `mysql.query(sql)`
return the same typed "simulated" result, since they have no connection at all.
Connect to a live server (or the in-process mock servers used by the test suite)
to get real rows.


---

## 7. Real connection pool (`import db`)

`db.pool(...)` is a bounded pool that really opens and reuses connections. It
fails closed: when every connection is checked out it raises, and it never
quietly creates an unpooled connection.

```python
import db

pool = db.pool({"path": "app.db", "max_connections": 4, "idle_timeout": 60})
conn = db.acquire(pool)               # a real sqlite3 handle
conn.execute("CREATE TABLE IF NOT EXISTS items (id INTEGER)")
db.release(pool, conn)

print(db.stats(pool))
# {'driver': 'sqlite', 'max_connections': 4, 'created': 1, 'open': 1,
#  'in_use': 0, 'idle': 1, 'evicted': 0, 'idle_timeout': 60,
#  'closed': False, 'simulated': False}

conn2 = db.acquire(pool)              # reused, same underlying connection
db.close_pool(pool)                   # closes idle connections
```

`db.pool("app.db")` is shorthand for `db.pool({"path": "app.db"})` (4 connections,
60 s idle timeout).

For PostgreSQL/MySQL the pool holds live wire connections:

```python
pool = db.pool({
    "driver": "postgres",
    "host": "127.0.0.1", "port": 5432,
    "user": "app", "password": "secret", "database": "appdb",
    "max_connections": 8, "timeout_ms": 800,
})
conn = db.acquire(pool)     # raises with the connect_error when no server is reachable
```

Pool rules:

* `:memory:` is rejected — each pooled connection would see a *different*
  database, which is not a pool.
* A sqlite pool requires the native engine; a pool of simulated connections is
  refused.
* Idle connections older than `idle_timeout` (seconds, `0` disables) are closed
  on the next acquire.
* `db.release(pool, conn)` rejects a connection that belongs to a different
  pool (or was already released).
* `db.stats(pool)` reports `created` / `open` / `in_use` / `idle`; `created` is
  the number of slots occupied by open connections.
* `db.close_pool(pool)` closes idle connections and marks the pool closed;
  checked-out connections are closed when they are released.

---

## 🔗 See Also

* [stdlib.md](stdlib.md) — `sqlite3` reference.
* [records.md](records.md) — compact in-memory record types.
