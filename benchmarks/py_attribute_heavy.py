# py_attribute_heavy.py - CPython twin of attribute_heavy.rdy
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

p = Point(0, 0)

import time

start = time.time()

total = 0
for i in range(1000000):
    p.x = p.x + 1
    p.y = p.y + 2
    total = p.x + p.y

elapsed = time.time() - start

print("result =", total)
print("elapsed_ms =", elapsed * 1000.0)
