# High-Performance Columnar DataFrames in RudyLang

RudyLang v7.10.0 includes a built-in **`dataframe`** module for ultra-fast, memory-efficient columnar tabular data manipulation written in pure ANSI C.

---

## ?? Overview

Unlike Python's Pandas which often requires heavyweight native C++ bindings, Rudy's `dataframe` is natively integrated into the VM:

* **Columnar Memory Storage**: Columns are stored as contiguous `ValueArray` sequences, maximizing CPU cache locality during column scans and filter operations.
* **Zero Overhead**: Direct translation between Rudy dictionaries/lists and C-arrays without intermediate copies.
* **Generational GC Aware**: All cell values participate in nursery/old-gen garbage collection.

---

## ?? API Reference

### 1. Creating a DataFrame
```python
import dataframe

data = {
    'product': ["Laptop", "Mouse", "Keyboard", "Monitor"],
    'price': [1200.0, 25.0, 75.0, 300.0],
    'stock': [15, 120, 50, 30]
}

df = dataframe.DataFrame(data)
print(df) # <DataFrame rows=4 cols=3>
```

### 2. Inspecting Shape & Columns
```python
print("Row count   :", df.count())     # or df.num_rows()
print("Column count:", df.num_cols())
print("Columns     :", df.columns())      # ['product', 'price', 'stock']
```

### 3. Filtering Rows (`df.filter`)
Supported filter operators: `>`, `<`, `>=`, `<=`, `==`, `!=`.
```python
# Filter expensive items
expensive = df.filter('price', '>', 100.0)
print("Expensive count:", expensive.count()) # 2
```

### 4. Selecting Columns (`df.select`)
```python
sub_df = df.select(['product', 'price'])
print(sub_df.columns()) # ['product', 'price']
```

### 5. Preview & Dictionary Export
```python
# First N rows
preview = df.head(2)

# Convert back to Rudy dictionary
dict_data = df.to_dict()
print(dict_data)
```
