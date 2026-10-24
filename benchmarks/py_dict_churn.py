# py_dict_churn.py - CPython twin of dict_churn.rdy (Grand Plan P1-1)
import time

N = 50000

start = time.perf_counter()

d = {}
for i in range(N):
    d["key" + str(i)] = i

total = 0
for i in range(N):
    if "key" + str(i) in d:
        total += d["key" + str(i)]

for i in range(0, N, 2):
    d["key" + str(i)] = -i

elapsed = time.perf_counter() - start

print("result =", total)
print("elapsed_ms =", elapsed * 1000.0)
