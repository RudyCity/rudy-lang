import time

start = time.perf_counter()

s = 0
i = 0
while i < 10000000:
    s += i
    i += 1

elapsed = time.perf_counter() - start
print("sum =", s)
print("elapsed_ms =", elapsed * 1000.0)
