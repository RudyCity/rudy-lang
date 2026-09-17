import sys

with open('README.md', 'r', encoding='utf-8') as f:
    content = f.read()

# Add to Python 3.12+ 100% Parity section
# or just add to the bullet points

new_bullets = '''- **Python 3.12+ Standard Library**: Includes natively compiled pickle, ctypes, multiprocessing, rozenset, memoryview, divmod, compile, and help.
- **Exception Groups (PEP 654)**: Full except* block syntax parsing and ExceptionGroup core classes natively integrated into the compiler.
'''

if 'Advanced Python Parity' in content:
    content = content.replace('Advanced Python Parity', 'Advanced Python Parity\n' + new_bullets)
else:
    # Just append it below Key Features
    content = content.replace('## Key Features', '## Key Features\n' + new_bullets)

with open('README.md', 'w', encoding='utf-8') as f:
    f.write(content)
