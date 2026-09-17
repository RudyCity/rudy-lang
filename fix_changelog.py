with open("CHANGELOG.md", "r") as f:
    text = f.read()

repl = """## [7.249.0] - 2026-09-17

### Added
- **Murni Binary Data**: Full Python parity for `bytes` and `bytearray` binary sequence types, including literals `b"..."`, built-in constructors, mutability (bytearray), and truthiness.
- **Tipe Bilangan Kompleks**: Full Python parity for `complex` numbers, including imaginary literals `j`, `complex()` built-in, and full arithmetic (`+`, `-`, `*`, `/`).

## [7.248.0] - 2026-09-17"""

text = text.replace("## [7.248.0] - 2026-09-17", repl)

with open("CHANGELOG.md", "w") as f:
    f.write(text)
