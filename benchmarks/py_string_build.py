# py_string_build.py - CPython twin of string_build.rdy (Grand Plan P1-1)
# Same N as the Rudy side (10000) for a fair pair.
import time

N = 10000

start = time.perf_counter()

s = ""
for i in range(N):
    s = s + "item-" + str(i) + ";"

elapsed = time.perf_counter() - start

print("result =", len(s))
print("elapsed_ms =", elapsed * 1000.0)
