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
| `orm.status([db_path])` | list | Migration records (`id`, `name`, `applied`) |
| `orm.has_many(model, foreign_key)` / `orm.belongs_to(...)` | dict | Relation descriptors |
| `orm.pool(host, port, max_connections)` | dict | Pool descriptor (metadata only) |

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

---

## 📦 5. Relations & pool descriptors

```python
rel_posts = orm.has_many("Post", foreign_key="user_id")
rel_user  = orm.belongs_to("User", foreign_key="user_id")
print(rel_posts["type"], rel_posts["model"])   # has_many Post

pool = orm.pool(host="127.0.0.1", port=5432, max_connections=20)
print(pool["status"])                          # connected (descriptor only)
```

Relations and the pool value are **metadata descriptors**: there is no lazy
loading and `orm.pool` does not open a socket.

---

## 🔗 See Also

* [stdlib.md](stdlib.md) — `sqlite3` reference.
* [records.md](records.md) — compact in-memory record types.
