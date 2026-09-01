# Active-Record ORM & Schema Query Engine in RudyLang

RudyLang includes a lightweight, zero-dependency **`orm`** module implemented in C11. It provides an Active-Record style Object-Relational Mapper, declarative schema modeling, migration utilities, and a chainable SQL query builder with native SQLite3 integration.

---

## ⚡ Key Highlights

* **Declarative Model Schemas**: Define database entities using Pythonic class definitions and `Field()` descriptors.
* **Chainable Fluent QueryBuilder**: Build parameterized SQL queries safely with method chaining (`.where()`, `.order_by()`, `.limit()`).
* **Built-in SQLite Integration**: Direct zero-copy data mapping between SQL rows and Rudy dictionary/model instances.

---

## 📦 API Reference & Guide

### 1. Defining Models & Schemas

```python
import orm

class User(orm.Model):
    id         = orm.Field("integer", primary_key=True, auto_increment=True)
    username   = orm.Field("text", nullable=False)
    email      = orm.Field("text", nullable=False)
    age        = orm.Field("integer", default=18)
    is_active  = orm.Field("boolean", default=True)

# Generate DDL CREATE TABLE statement automatically
print(User.to_create_table_sql())
```

---

### 2. CRUD Operations (Create, Read, Update, Delete)

```python
import orm
import sqlite3

# 1. Connect to database
db = sqlite3.connect("app.db")
User.bind(db)
User.create_table()

# 2. CREATE
alice = User(username="alice", email="alice@example.com", age=25)
alice.save()
print("Created User ID:", alice.id)

# 3. READ (Queries)
user = User.find(1) # Find by primary key
print("Found user:", user.username, user.email)

# 4. UPDATE
user.age = 26
user.save()

# 5. DELETE
user.delete()
```

---

### 3. Chainable QueryBuilder (`orm.QueryBuilder`)

```python
import orm

# Construct complex SQL queries programmatically
qb = orm.QueryBuilder("users")
query_sql = (qb
    .select(["id", "username", "email"])
    .where("age", ">=", 21)
    .where("is_active", "==", True)
    .order_by("username", desc=False)
    .limit(10)
    .offset(0)
    .to_sql()
)

print("Generated SQL:\n", query_sql)
# SELECT id, username, email FROM users WHERE age >= ? AND is_active == ? ORDER BY username ASC LIMIT 10 OFFSET 0
```

### 4. Database Schema Migrations & Relational Models

```python
import orm

# 1. Register Database Migrations
orm.migration("001", "create_users",
    "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);",
    "DROP TABLE users;"
)

# 2. Run Pending Migrations
applied_count = orm.migrate("production.db")
print("Migrations applied:", applied_count)

# 3. Inspect Migration Status
status = orm.status()
print("Migration Status List:", status)

# 4. Declare Model Relationships
rel_posts = orm.has_many("Post", foreign_key="user_id")
rel_user  = orm.belongs_to("User", foreign_key="user_id")
print("Relation Type:", rel_posts["type"], "->", rel_posts["model"])

# 5. Initialize Connection Pool
db_pool = orm.pool(host="127.0.0.1", port=5432, max_connections=20)
print("Pool Status:", db_pool["status"]) # "connected"
```

---

## 🔒 Security & SQL Injection Protection

All queries generated via `orm.QueryBuilder` and `Model.where()` use parameterized statements (`?` placeholders) when bound to database connections, preventing SQL injection vulnerabilities.

---

## 🔗 See Also

* [`stdlib.md`](stdlib.md) — Standard library reference including `sqlite3` and `json`.
* [`records.md`](records.md) — Compact in-memory record types for fast tabular caching.
