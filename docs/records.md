# Compact Record Types in RudyLang

RudyLang v7.9.0 introduced **Compact Records** — lightweight, fixed-schema data structures designed for maximum cache efficiency and minimal memory footprint.

---

## ?? Why Records?

In Python and dynamic languages, class instances and dictionaries allocate a hash table per instance to store dynamic attributes. This causes significant memory overhead:

| Structure | Memory Overhead | Property Access | Mutable? |
|---|---|---|---|
| **Class Instance (`class`)** | High (Heap object + dynamic `Table` hash map) | Hash Lookup | Yes |
| **Dictionary (`dict`)** | High (Dynamic hash buckets + collision chains) | Hash Lookup | Yes |
| **Compact Record (`record`)** | **Minimal (~75% less memory, flat C array)** | **Direct Offset / Linear Index** | **Yes** |

---

## ?? Syntax & Definition

### 1. Basic Declaration & Instantiation
```python
# Define a 3D Point record
record Point(x, y, z)

p = Point(10, 20, 30)
print(p)         # Point(x=10, y=20, z=30)
print(p.x, p.y)  # 10 20
```

### 2. Gradual Type Annotations
Records support Pythonic type annotations for fields:
```python
record User(id: int, name: str, active: bool)

u = User(101, "Alice", True)
print("User name:", u.name, "Active:", u.active)
```

### 3. Field Mutation & GC Safety
Record fields are mutable in-place with automatic **GC write barriers**:
```python
p.x = 99
print("Updated x:", p.x) # 99
```

---

## ?? Memory Layout (C11 Engine)

Records are represented in C as a flat pointer to their metadata definition and an inline array of `Value`:

```c
typedef struct {
    Obj obj;
    ObjString* name;
    int fieldCount;
    ObjString** fieldNames;
} ObjRecordDef;

typedef struct {
    Obj obj;
    ObjRecordDef* def;
    Value* fields; // Flat contiguous C array of field values
} ObjRecord;
```

---

## ?? Best Practices
* Use **`record`** for structured tabular data, geometric points, network packets, and domain models where field names are fixed.
* Use **`class`** when full object-oriented inheritance, method overriding, and dynamic attribute monkey-patching are required.
