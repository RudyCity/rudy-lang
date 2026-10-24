import sys

with open('src/stdlib/builtin_core.c', 'r', encoding='utf-8') as f:
    content = f.read()

# Fix tuple->items[0] -> tuple->items.values[0]
content = content.replace('tuple->items[0] = IS_INT', 'tuple->items.values[0] = IS_INT')
content = content.replace('tuple->items[1] = IS_INT', 'tuple->items.values[1] = IS_INT')

# Fix AS_NATIVE(target)->name -> AS_NATIVE(target)->name->chars
content = content.replace('AS_NATIVE(target)->name);', 'AS_NATIVE(target)->name->chars);')

with open('src/stdlib/builtin_core.c', 'w', encoding='utf-8') as f:
    f.write(content)
