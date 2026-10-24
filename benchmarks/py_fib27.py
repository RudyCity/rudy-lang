import time

start = time.perf_counter()

def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

r = fib(27)
elapsed = time.perf_counter() - start
print("fib(27) =", r)
print("elapsed_ms =", elapsed * 1000.0)
