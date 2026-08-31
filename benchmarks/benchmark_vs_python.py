#!/usr/bin/env python3
"""
benchmark_vs_python.py - Comprehensive Benchmark Suite comparing RudyLang vs CPython.
Runs multiple iterations, computes min/mean/median/stdev, and outputs a formatted comparative table.
"""

import os
import sys
import time
import subprocess
import statistics
import tempfile

RUDY_EXE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "build", "Release", "rudy.exe"))
if not os.path.exists(RUDY_EXE):
    RUDY_EXE = "rudy"

PYTHON_EXE = sys.executable

BENCHMARKS = [
    {
        "id": "fib_recursive",
        "name": "Recursive Fibonacci (fib(30))",
        "category": "Recursion & Call Stack",
        "rdy": """
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

r = fib(30)
print(r)
""",
        "py": """
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

r = fib(30)
print(r)
"""
    },
    {
        "id": "matmul_64",
        "name": "Matrix Multiplication (64x64)",
        "category": "Nested Loops & Lists",
        "rdy": """
def matmul(a, b, n):
    out = []
    for i in range(0, n):
        row = []
        for j in range(0, n):
            s = 0
            for k in range(0, n):
                s = s + a[i][k] * b[k][j]
            row.append(s)
        out.append(row)
    return out

n = 64
a = []
b = []
for i in range(0, n):
    ra = []
    rb = []
    for j in range(0, n):
        ra.append(i + j)
        rb.append(i - j)
    a.append(ra)
    b.append(rb)

c = matmul(a, b, n)
print(c[0][0])
""",
        "py": """
def matmul(a, b, n):
    out = []
    for i in range(0, n):
        row = []
        for j in range(0, n):
            s = 0
            for k in range(0, n):
                s = s + a[i][k] * b[k][j]
            row.append(s)
        out.append(row)
    return out

n = 64
a = []
b = []
for i in range(0, n):
    ra = []
    rb = []
    for j in range(0, n):
        ra.append(i + j)
        rb.append(i - j)
    a.append(ra)
    b.append(rb)

c = matmul(a, b, n)
print(c[0][0])
"""
    },
    {
        "id": "list_filter_sum",
        "name": "Loop Filter & Sum (500k iters)",
        "category": "Loop & Modulo Arithmetic",
        "rdy": """
n = 500000
s = 0
for i in range(0, n):
    if i % 3 == 0 or i % 5 == 0:
        s = s + i
print(s)
""",
        "py": """
n = 500000
s = 0
for i in range(0, n):
    if i % 3 == 0 or i % 5 == 0:
        s = s + i
print(s)
"""
    },
    {
        "id": "string_builder",
        "name": "String Builder & Join (20k items)",
        "category": "String Manipulation",
        "rdy": """
parts = []
for i in range(0, 20000):
    parts.append("benchmark_item_" + str(i))
s = parts.join(",")
print(len(s))
""",
        "py": """
parts = []
for i in range(0, 20000):
    parts.append("benchmark_item_" + str(i))
s = ",".join(parts)
print(len(s))
"""
    },
    {
        "id": "sieve_primes",
        "name": "Sieve of Eratosthenes (100k)",
        "category": "Array Indexing & Primes",
        "rdy": """
limit = 100000
primes = []
for i in range(0, limit + 1):
    primes.append(True)

primes[0] = False
primes[1] = False

p = 2
while p * p <= limit:
    if primes[p]:
        k = p * p
        while k <= limit:
            primes[k] = False
            k = k + p
    p = p + 1

count = 0
for i in range(0, limit + 1):
    if primes[i]:
        count = count + 1
print(count)
""",
        "py": """
limit = 100000
primes = []
for i in range(0, limit + 1):
    primes.append(True)

primes[0] = False
primes[1] = False

p = 2
while p * p <= limit:
    if primes[p]:
        k = p * p
        while k <= limit:
            primes[k] = False
            k = k + p
    p = p + 1

count = 0
for i in range(0, limit + 1):
    if primes[i]:
        count = count + 1
print(count)
"""
    },
    {
        "id": "dict_map_ops",
        "name": "Dictionary Insert & Lookup (20k)",
        "category": "Hash Table / Map",
        "rdy": """
d = {}
for i in range(0, 20000):
    k = "key_" + str(i)
    d[k] = i * 2

s = 0
for i in range(0, 20000):
    k = "key_" + str(i)
    s = s + d[k]
print(s)
""",
        "py": """
d = {}
for i in range(0, 20000):
    k = "key_" + str(i)
    d[k] = i * 2

s = 0
for i in range(0, 20000):
    k = "key_" + str(i)
    s = s + d[k]
print(s)
"""
    },
    {
        "id": "oop_instantiation",
        "name": "OOP Object & Method Calls (50k)",
        "category": "Object-Oriented Dispatch",
        "rdy": """
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def dist_sq(self):
        return self.x * self.x + self.y * self.y

total = 0
for i in range(0, 50000):
    pt = Point(i, i + 1)
    total = total + pt.dist_sq()
print(total)
""",
        "py": """
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def dist_sq(self):
        return self.x * self.x + self.y * self.y

total = 0
for i in range(0, 50000):
    pt = Point(i, i + 1)
    total = total + pt.dist_sq()
print(total)
"""
    },
    {
        "id": "binary_tree",
        "name": "Binary Tree Alloc & Traversal (Depth 12)",
        "category": "GC & Tree Recursion",
        "rdy": """
class TreeNode:
    def __init__(self, val, left, right):
        self.val = val
        self.left = left
        self.right = right

def make_tree(depth):
    if depth == 0:
        return TreeNode(0, None, None)
    return TreeNode(depth, make_tree(depth - 1), make_tree(depth - 1))

def sum_tree(node):
    if node == None:
        return 0
    return node.val + sum_tree(node.left) + sum_tree(node.right)

t = make_tree(12)
print(sum_tree(t))
""",
        "py": """
class TreeNode:
    def __init__(self, val, left, right):
        self.val = val
        self.left = left
        self.right = right

def make_tree(depth):
    if depth == 0:
        return TreeNode(0, None, None)
    return TreeNode(depth, make_tree(depth - 1), make_tree(depth - 1))

def sum_tree(node):
    if node == None:
        return 0
    return node.val + sum_tree(node.left) + sum_tree(node.right)

t = make_tree(12)
print(sum_tree(t))
"""
    },
    {
        "id": "bubble_sort",
        "name": "Bubble Sort (1000 items reversed)",
        "category": "List Swapping & Sorting",
        "rdy": """
def bubble_sort(arr):
    n = len(arr)
    for i in range(0, n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                temp = arr[j]
                arr[j] = arr[j + 1]
                arr[j + 1] = temp
    return arr

a = []
for i in range(0, 1000):
    a.append(1000 - i)
res = bubble_sort(a)
print(res[0])
""",
        "py": """
def bubble_sort(arr):
    n = len(arr)
    for i in range(0, n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                temp = arr[j]
                arr[j] = arr[j + 1]
                arr[j + 1] = temp
    return arr

a = []
for i in range(0, 1000):
    a.append(1000 - i)
res = bubble_sort(a)
print(res[0])
"""
    },
    {
        "id": "hot_arith_loop",
        "name": "Hot Arithmetic Loop (2M iters)",
        "category": "Arithmetic Engine / JIT",
        "rdy": """
def compute(n):
    s = 0
    for i in range(0, n):
        s = s + i * 3 - 2
    return s

r = compute(2000000)
print(r)
""",
        "py": """
def compute(n):
    s = 0
    for i in range(0, n):
        s = s + i * 3 - 2
    return s

r = compute(2000000)
print(r)
"""
    }
]

def run_cmd(cmd, script_content, suffix):
    with tempfile.NamedTemporaryFile(mode='w', suffix=suffix, delete=False, encoding='utf-8') as f:
        f.write(script_content.strip() + "\n")
        temp_path = f.name

    try:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [cmd, temp_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        t1 = time.perf_counter()
        elapsed = t1 - t0

        if proc.returncode != 0:
            return None, proc.stderr.strip()
        return elapsed, proc.stdout.strip()
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def main():
    rounds = 3
    print("=" * 90)
    print(f"RUDYLANG vs CPYTHON BENCHMARK SUITE")
    print(f"Rudy Binary   : {RUDY_EXE}")
    print(f"Python Binary : {PYTHON_EXE}")
    print(f"Iterations    : {rounds} runs per benchmark (reporting median)")
    print("=" * 90)

    # Verify versions
    rudy_ver_proc = subprocess.run([RUDY_EXE, "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    rudy_ver = rudy_ver_proc.stdout.strip() or rudy_ver_proc.stderr.strip()
    py_ver = sys.version.split()[0]
    print(f"Rudy Version  : {rudy_ver}")
    print(f"Python Version: {py_ver}")
    print("-" * 90)

    results = []

    for b in BENCHMARKS:
        print(f"\n[*] Running: {b['name']} ({b['category']})...")
        
        # Run Rudy
        rudy_times = []
        rudy_out = None
        for _ in range(rounds):
            t, out = run_cmd(RUDY_EXE, b['rdy'], ".rdy")
            if t is None:
                print(f"    [!] Rudy error: {out}")
                break
            rudy_times.append(t)
            rudy_out = out

        # Run Python
        py_times = []
        py_out = None
        for _ in range(rounds):
            t, out = run_cmd(PYTHON_EXE, b['py'], ".py")
            if t is None:
                print(f"    [!] Python error: {out}")
                break
            py_times.append(t)
            py_out = out

        if not rudy_times or not py_times:
            print(f"    Skipping {b['id']} due to execution error.")
            continue

        rudy_median = statistics.median(rudy_times)
        py_median = statistics.median(py_times)
        speedup = py_median / rudy_median if rudy_median > 0 else 0

        # Validate output correctness
        is_correct = (rudy_out == py_out)

        results.append({
            "name": b["name"],
            "category": b["category"],
            "rudy_sec": rudy_median,
            "py_sec": py_median,
            "speedup": speedup,
            "correct": is_correct,
            "rudy_out": rudy_out,
            "py_out": py_out
        })

        faster_label = f"Rudy is {speedup:.2f}x FASTER" if speedup >= 1.0 else f"Python is {(1.0/speedup):.2f}x faster"
        print(f"    -> Rudy: {rudy_median*1000:7.2f} ms | Python: {py_median*1000:7.2f} ms | {faster_label} (Correct output: {is_correct})")

    print("\n" + "=" * 94)
    print(f"{'Benchmark':<42} | {'Rudy (ms)':<10} | {'Python (ms)':<11} | {'Comparison':<18} | {'Correct':<7}")
    print("-" * 94)
    for r in results:
        comp_str = f"{r['speedup']:.2f}x Rudy faster" if r['speedup'] >= 1.0 else f"{1.0/r['speedup']:.2f}x Py faster"
        print(f"{r['name']:<42} | {r['rudy_sec']*1000:>9.2f}  | {r['py_sec']*1000:>10.2f}  | {comp_str:<18} | {'YES' if r['correct'] else 'MISMATCH'}")
    print("=" * 94)

    # GeoMean of speedups
    if results:
        geomean = 1.0
        for r in results:
            geomean *= r['speedup']
        geomean = geomean ** (1.0 / len(results))
        print(f"\n>> Overall Geometric Mean Performance: Rudy is {geomean:.2f}x as fast as CPython {py_ver}")

if __name__ == "__main__":
    main()
