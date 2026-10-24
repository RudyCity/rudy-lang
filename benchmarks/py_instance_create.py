# py_instance_create.py - CPython twin of instance_create.rdy (P1-4)
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

import time

start = time.time()

acc = 0
for i in range(200000):
    p = Point(i, i + 1)
    acc += p.x

elapsed = time.time() - start

print("result =", acc)
print("elapsed_ms =", elapsed * 1000.0)
