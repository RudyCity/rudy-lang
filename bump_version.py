import sys

with open('include/rudy/common.h', 'r', encoding='utf-8') as f:
    content = f.read()

content = content.replace('7.251.0', '7.252.0')

with open('include/rudy/common.h', 'w', encoding='utf-8') as f:
    f.write(content)
