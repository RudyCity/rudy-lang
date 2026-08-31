# Compact Record Types in RudyLang

RudyLang includes **Compact Records** — lightweight, fixed-schema data structures designed for maximum cache efficiency, minimal memory footprint, and high-speed property access.

---

## ⚡ Why Compact Records?

In Python and other dynamic languages, class instances and dictionaries allocate dynamic hash tables (`dict`) per instance to store attributes. This incurs significant memory and pointer-chasing overhead:

| Structure | Memory Overhead | Property Access | Mutable? | Fixed Schema? |
|---|---|---|---|---|
| **Class Instance (`class`)** | High (Heap object + dynamic `Table` hash map) | Hash Lookup | Yes | No |
| **Dictionary (`dict`)** | High (Dynamic hash buckets + collision chains) | Hash Lookup | Yes | No |
| **Compact Record (`record`)** | **Minimal (~75% less memory, flat contiguous C array)** | **Direct Offset / Linear Index** | **Yes** | **Yes** |

---

## 📦 Syntax & Usage

### 1. Basic Declaration & Instantiation
```python
# Define a 3D Point record
record Point(x, y, z)

p = Point(10.0, 20.0, 30.0)
print(p)         # Point(x=10.0, y=20.0, z=30.0)
print(p.x, p.y)  # 10.0 20.0
```

### 2. Gradual Type Annotations
Records support Pythonic type annotations for fields:
```python
record User(id: int, name: str, active: bool)

u = User(101, "Alice", True)
print("User name:", u.name, "Active:", u.active)
```

### 3. Field Mutation & GC Write Barriers
Record fields are mutable in-place with automatic **GC write barriers** (`reallocate` and `tableSet` safe):
```python
p.x = 99.5
print("Updated x:", p.x) # 99.5
```

### 4. Pattern Matching with Records
```python
record Shape(kind: str, radius: float)

s = Shape("circle", 5.0)

match s:
    case Shape("circle", r):
        print("Circle with radius:", r)
    case Shape("square", side):
        print("Square with side:", side)
    case _:
        print("Unknown shape")
```

---

## 🏗️ C11 Memory Representation

Records are represented in C as a single pointer to their shared metadata schema descriptor and a flat, contiguous inline array of `Value`:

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
    Value* fields; // Flat contiguous C array of field values (no hash map overhead)
} ObjRecord;
```

---

## 🔗 See Also

* [`types.md`](types.md) — Rudy type system, coercions, and equality semantics.
* [`dataframe.md`](dataframe.md) — Columnar DataFrames for tabular data analysis.
* [`gc.md`](gc.md) — Generational Mark-and-Sweep Garbage Collector.
