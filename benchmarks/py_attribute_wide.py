# py_attribute_wide.py - CPython twin of attribute_wide.rdy (P1-4)
class Wide:
    def __init__(self):
        self.a1 = 0
        self.a2 = 1
        self.a3 = 2
        self.a4 = 3
        self.a5 = 4
        self.a6 = 5
        self.a7 = 6
        self.a8 = 7
        self.a9 = 8
        self.a10 = 9

w = Wide()

import time

start = time.time()

for i in range(300000):
    w.a1 = w.a1 + 1
    w.a5 = w.a5 + 2

elapsed = time.time() - start

print("result =", w.a1 + w.a5)
print("elapsed_ms =", elapsed * 1000.0)
