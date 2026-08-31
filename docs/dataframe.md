# High-Performance Columnar DataFrames in RudyLang

RudyLang includes a built-in **`dataframe`** module for ultra-fast, memory-efficient columnar tabular data manipulation written in pure ANSI C (C11).

---

## ⚡ Overview & Key Benefits

Unlike Python Pandas which often requires heavyweight native C++ bindings, Rudy's `dataframe` is natively integrated into the VM:

* **Columnar Memory Storage**: Columns are stored as contiguous `ValueArray` sequences, maximizing CPU cache locality during column scans and filter operations.
* **Zero Overhead**: Direct translation between Rudy dictionaries/lists and C-arrays without intermediate copies.
* **Generational GC Aware**: All cell values participate in nursery/old-gen garbage collection.
* **SIMD & Parallel Scans**: Vectorized filtering and aggregation operations.

---

## 📦 API Reference

### 1. Creating a DataFrame
```python
import dataframe

data = {
    'product': ["Laptop", "Mouse", "Keyboard", "Monitor", "Headphones"],
    'price': [1200.0, 25.0, 75.0, 300.0, 150.0],
    'stock': [15, 120, 50, 30, 80],
    'category': ["Electronics", "Accessories", "Accessories", "Electronics", "Accessories"]
}

df = dataframe.DataFrame(data)
print(df) # <DataFrame rows=5 cols=4>
```

---

### 2. Inspecting Shape, Columns & Summary Statistics
```python
print("Row count   :", df.count())     # or df.num_rows()
print("Column count:", df.num_cols())
print("Columns     :", df.columns())      # ['product', 'price', 'stock', 'category']

# Head & Tail Previews
print("First 2 rows:\n", df.head(2))
print("Last 2 rows :\n", df.tail(2))
```

---

### 3. Filtering Rows (`df.filter`)
Supported filter operators: `>`, `<`, `>=`, `<=`, `==`, `!=`.

```python
# Filter items with price > 100.0
expensive = df.filter('price', '>', 100.0)
print("Expensive count:", expensive.count()) # 3

# Filter specific category
accessories = df.filter('category', '==', 'Accessories')
print("Accessories count:", accessories.count()) # 3
```

---

### 4. Selecting & Projecting Columns (`df.select`)
```python
sub_df = df.select(['product', 'price'])
print(sub_df.columns()) # ['product', 'price']
```

---

### 5. Aggregations & Summary Computations
```python
print("Total Inventory Value:", df.sum('price'))
print("Average Item Price   :", df.mean('price'))
print("Maximum Stock Count  :", df.max('stock'))
print("Minimum Stock Count  :", df.min('stock'))
```

---

### 6. Conversions & Serialization
```python
# Convert back to Rudy dictionary
dict_data = df.to_dict()
print("Exported Dictionary:", dict_data)

# Export to CSV / JSON format
# df.to_csv("inventory.csv")
# df.to_json("inventory.json")
```

---

## 🔗 See Also

* [`records.md`](records.md) — Compact in-memory fixed-schema records.
* [`torch.md`](torch.md) — Multidimensional tensor operations.
* [`stdlib.md`](stdlib.md) — Standard CSV and JSON parsing modules.
