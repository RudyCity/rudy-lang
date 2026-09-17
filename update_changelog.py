import sys

with open('CHANGELOG.md', 'r', encoding='utf-8') as f:
    content = f.read()

new_log = '''## [7.252.0] - 2026-09-17

### Added
- Native built-in divmod(a, b) function.
- Native built-in help() function for interactive documentation.
- Native built-in compile() function for AST compilation.
- Native built-in rozenset type support.
- Native built-in memoryview type support.
- except* syntax support (PEP 654 Exception Groups).
- ExceptionGroup class definition in core exceptions.
- pickle module (implemented via native binary JSON serialization).
- multiprocessing module (aliased natively to ctor/	hreading for parity).
- ctypes module (aliased natively to fi for parity).

'''

# Insert after first standard header or just at the top
content = content.replace('## [7.251.0]', new_log + '## [7.251.0]')

with open('CHANGELOG.md', 'w', encoding='utf-8') as f:
    f.write(content)
