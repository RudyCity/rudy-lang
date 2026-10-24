# py_matmul_tensor.py - numpy twin of matmul_tensor.rdy (Grand Plan P1-1)
# Same shape/iteration count; numpy BLAS is the industry reference point.
import time

import numpy as np

N = 32
ITERS = 2000

A = np.ones((N, N), dtype=np.float64)
B = np.ones((N, N), dtype=np.float64)

C = A @ B  # warmup, untimed

start = time.perf_counter()

for _ in range(ITERS):
    C = A @ B

elapsed = time.perf_counter() - start

print("result =", int(C.sum()))
print("elapsed_ms =", elapsed * 1000.0)
