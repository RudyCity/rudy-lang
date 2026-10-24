# py_method_call.py - CPython twin of method_call.rdy (Grand Plan P1-1)
import time


class Counter:
    def __init__(self, start):
        self.v = start

    def bump(self, by):
        self.v = self.v + by
        return self.v


c = Counter(0)

start = time.perf_counter()

total = 0
for i in range(1000000):
    total = c.bump(1)

elapsed = time.perf_counter() - start

print("result =", total)
print("elapsed_ms =", elapsed * 1000.0)
