with open('src/core/object_print.c', 'r') as f:
    text = f.read()

text = text.replace('printf("\\x%02x", c);', 'printf("\\\\x%02x", c);')
text = text.replace('snprintf(str + len, capacity - len, "\\x%02x", c);', 'snprintf(str + len, capacity - len, "\\\\x%02x", c);')

with open('src/core/object_print.c', 'w') as f:
    f.write(text)
