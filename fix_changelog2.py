with open("CHANGELOG.md", "r") as f:
    text = f.read()

repl = """## [7.250.0] - 2026-09-17

### Added
- **Delegasi Sub-Generator**: Full Python parity for `yield` and `yield from` as expressions. They now evaluate to values correctly according to the expression parser, and seamlessly integrate with the `OP_ITER` eager generator evaluation system.

## [7.249.0] - 2026-09-17"""

text = text.replace("## [7.249.0] - 2026-09-17", repl)

with open("CHANGELOG.md", "w") as f:
    f.write(text)
