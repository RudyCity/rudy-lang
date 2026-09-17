import re
with open('.agents/skills/rudy-syntax-fundamentals/SKILL.md', 'r', encoding='utf-8') as f:
    text = f.read()

# Remove the whole bad section
idx = text.find('## 9. Rust-Like Error Handling')
if idx != -1:
    text = text[:idx]

new_section = '''## 9. Rust-Like Error Handling (v7.254.0+)

Rudy incorporates Rust's paradigm of *fearless error handling* through native `Result` and `Option` primitives in the core VM globals.

### Option & Result Types
- `Some(value)`: Wraps a definite value.
- `Ok(value)`: Wraps a successful result.
- `Err(error)`: Wraps an error object or message.

### Safe Unwrapping
- `unwrap(obj)`: Extracts the value from `Ok` or `Some`. Panics immediately if called on an `Err`.
- `unwrap_or(obj, fallback)`: Extracts the value, or returns `fallback` if `Err` or `None`.
- `unwrap_or_else(obj, callback)`: Extracts the value, or executes the `callback` (lazy evaluation) and returns its result if `Err` or `None`.
- `panic(msg)`: Halts the VM instantly without triggering standard `try/except` chains, similar to Rust's `panic!` macro.

```python
# Pattern Matching over Result
res = Ok("Data connected")

match res['__variant__']:
    case 'Ok':
        print("Success:", unwrap(res))
    case 'Err':
        print("Error:", res['error'])

# Safe extraction with unwrap_or
val = unwrap_or(Err("Network lost"), "Local Cache") # Returns "Local Cache"

# Lazy extraction with unwrap_or_else
val2 = unwrap_or_else(Err("DB Dead"), lambda: reconnect_db())
```
'''

text += new_section

with open('.agents/skills/rudy-syntax-fundamentals/SKILL.md', 'w', encoding='utf-8') as f:
    f.write(text)
