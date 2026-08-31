#!/usr/bin/env python3
"""
benchmark_vs_python.py - Comprehensive Benchmark Suite comparing RudyLang vs CPython.
Measures both Pure VM Internal Computation Time and Total Process Execution Time.
"""

import os
import sys
import time
import subprocess
import statistics
import tempfile
import re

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

_t0 = clock()
r = fib(30)
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(r))
""",
        "py": """
import time
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

_t0 = time.perf_counter()
r = fib(30)
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(r))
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

_t0 = clock()
c = matmul(a, b, n)
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(c[0][0]))
""",
        "py": """
import time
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

_t0 = time.perf_counter()
c = matmul(a, b, n)
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(c[0][0]))
"""
    },
    {
        "id": "list_filter_sum",
        "name": "Loop Filter & Sum (500k iters)",
        "category": "Loop & Modulo Arithmetic",
        "rdy": """
n = 500000
_t0 = clock()
s = 0
for i in range(0, n):
    if i % 3 == 0 or i % 5 == 0:
        s = s + i
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(s))
""",
        "py": """
import time
n = 500000
_t0 = time.perf_counter()
s = 0
for i in range(0, n):
    if i % 3 == 0 or i % 5 == 0:
        s = s + i
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(s))
"""
    },
    {
        "id": "string_builder",
        "name": "String Builder & Join (20k items)",
        "category": "String Manipulation",
        "rdy": """
_t0 = clock()
parts = []
for i in range(0, 20000):
    parts.append("benchmark_item_" + str(i))
s = parts.join(",")
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(len(s)))
""",
        "py": """
import time
_t0 = time.perf_counter()
parts = []
for i in range(0, 20000):
    parts.append("benchmark_item_" + str(i))
s = ",".join(parts)
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(len(s)))
"""
    },
    {
        "id": "sieve_primes",
        "name": "Sieve of Eratosthenes (100k)",
        "category": "Array Indexing & Primes",
        "rdy": """
limit = 100000
_t0 = clock()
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
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(count))
""",
        "py": """
import time
limit = 100000
_t0 = time.perf_counter()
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
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(count))
"""
    },
    {
        "id": "dict_map_ops",
        "name": "Dictionary Insert & Lookup (20k)",
        "category": "Hash Table / Map",
        "rdy": """
_t0 = clock()
d = {}
for i in range(0, 20000):
    k = "key_" + str(i)
    d[k] = i * 2

s = 0
for i in range(0, 20000):
    k = "key_" + str(i)
    s = s + d[k]
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(s))
""",
        "py": """
import time
_t0 = time.perf_counter()
d = {}
for i in range(0, 20000):
    k = "key_" + str(i)
    d[k] = i * 2

s = 0
for i in range(0, 20000):
    k = "key_" + str(i)
    s = s + d[k]
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(s))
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

_t0 = clock()
total = 0
for i in range(0, 50000):
    pt = Point(i, i + 1)
    total = total + pt.dist_sq()
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(total))
""",
        "py": """
import time
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def dist_sq(self):
        return self.x * self.x + self.y * self.y

_t0 = time.perf_counter()
total = 0
for i in range(0, 50000):
    pt = Point(i, i + 1)
    total = total + pt.dist_sq()
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(total))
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

_t0 = clock()
t = make_tree(12)
r = sum_tree(t)
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(r))
""",
        "py": """
import time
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

_t0 = time.perf_counter()
t = make_tree(12)
r = sum_tree(t)
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(r))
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

_t0 = clock()
res = bubble_sort(a)
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(res[0]))
""",
        "py": """
import time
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

_t0 = time.perf_counter()
res = bubble_sort(a)
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(res[0]))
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

_t0 = clock()
r = compute(2000000)
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(r))
""",
        "py": """
import time
def compute(n):
    s = 0
    for i in range(0, n):
        s = s + i * 3 - 2
    return s

_t0 = time.perf_counter()
r = compute(2000000)
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(r))
"""
    },
    {
        "id": "quicksort_500",
        "name": "In-Place QuickSort (500 reversed items)",
        "category": "Divide & Conquer Sorting",
        "rdy": """
def partition(arr, low, high):
    pivot = arr[high]
    i = low - 1
    for j in range(low, high):
        if arr[j] <= pivot:
            i = i + 1
            temp = arr[i]
            arr[i] = arr[j]
            arr[j] = temp
    temp = arr[i + 1]
    arr[i + 1] = arr[high]
    arr[high] = temp
    return i + 1

def quicksort_range(arr, low, high):
    if low < high:
        pi = partition(arr, low, high)
        quicksort_range(arr, low, pi - 1)
        quicksort_range(arr, pi + 1, high)

def quicksort(arr):
    quicksort_range(arr, 0, len(arr) - 1)
    return arr

a = []
for i in range(0, 500):
    a.append(500 - i)

_t0 = clock()
res = quicksort(a)
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(res[0]))
""",
        "py": """
import time
import sys
sys.setrecursionlimit(50000)

def partition(arr, low, high):
    pivot = arr[high]
    i = low - 1
    for j in range(low, high):
        if arr[j] <= pivot:
            i = i + 1
            temp = arr[i]
            arr[i] = arr[j]
            arr[j] = temp
    temp = arr[i + 1]
    arr[i + 1] = arr[high]
    arr[high] = temp
    return i + 1

def quicksort_range(arr, low, high):
    if low < high:
        pi = partition(arr, low, high)
        quicksort_range(arr, low, pi - 1)
        quicksort_range(arr, pi + 1, high)

def quicksort(arr):
    quicksort_range(arr, 0, len(arr) - 1)
    return arr

a = []
for i in range(0, 500):
    a.append(500 - i)

_t0 = time.perf_counter()
res = quicksort(a)
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(res[0]))
"""
    },
    {
        "id": "knapsack_dp",
        "name": "0/1 Knapsack DP (50 items, cap 500)",
        "category": "Dynamic Programming",
        "rdy": """
def knapsack(weights, values, capacity):
    n = len(weights)
    dp = []
    for i in range(0, n + 1):
        row = []
        for w in range(0, capacity + 1):
            row.append(0)
        dp.append(row)

    for i in range(1, n + 1):
        wt = weights[i - 1]
        val = values[i - 1]
        for w in range(1, capacity + 1):
            if wt <= w:
                incl = val + dp[i - 1][w - wt]
                excl = dp[i - 1][w]
                if incl > excl:
                    dp[i][w] = incl
                else:
                    dp[i][w] = excl
            else:
                dp[i][w] = dp[i - 1][w]
    return dp[n][capacity]

weights = []
values = []
for i in range(0, 50):
    weights.append((i % 15) + 1)
    values.append((i * 7 % 50) + 5)

_t0 = clock()
res = knapsack(weights, values, 500)
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(res))
""",
        "py": """
import time
def knapsack(weights, values, capacity):
    n = len(weights)
    dp = []
    for i in range(0, n + 1):
        row = []
        for w in range(0, capacity + 1):
            row.append(0)
        dp.append(row)

    for i in range(1, n + 1):
        wt = weights[i - 1]
        val = values[i - 1]
        for w in range(1, capacity + 1):
            if wt <= w:
                incl = val + dp[i - 1][w - wt]
                excl = dp[i - 1][w]
                if incl > excl:
                    dp[i][w] = incl
                else:
                    dp[i][w] = excl
            else:
                dp[i][w] = dp[i - 1][w]
    return dp[n][capacity]

weights = []
values = []
for i in range(0, 50):
    weights.append((i % 15) + 1)
    values.append((i * 7 % 50) + 5)

_t0 = time.perf_counter()
res = knapsack(weights, values, 500)
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(res))
"""
    },
    {
        "id": "lcs_dp",
        "name": "Longest Common Subsequence (200x200)",
        "category": "2D Matrix DP",
        "rdy": """
def lcs(s1, s2):
    m = len(s1)
    n = len(s2)
    dp = []
    for i in range(0, m + 1):
        row = []
        for j in range(0, n + 1):
            row.append(0)
        dp.append(row)

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                v1 = dp[i - 1][j]
                v2 = dp[i][j - 1]
                if v1 > v2:
                    dp[i][j] = v1
                else:
                    dp[i][j] = v2
    return dp[m][n]

str1 = "BACGTCAGTCAGTCAGTCAGTACGTACGTACGTACGTCAGTCAGTCAGT" * 4
str2 = "TACGTCAGTCAGTCAGTCAGTACGTTACGTACGTACAGTCAGTCAGTCG" * 4

_t0 = clock()
res = lcs(str1, str2)
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(res))
""",
        "py": """
import time
def lcs(s1, s2):
    m = len(s1)
    n = len(s2)
    dp = []
    for i in range(0, m + 1):
        row = []
        for j in range(0, n + 1):
            row.append(0)
        dp.append(row)

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                v1 = dp[i - 1][j]
                v2 = dp[i][j - 1]
                if v1 > v2:
                    dp[i][j] = v1
                else:
                    dp[i][j] = v2
    return dp[m][n]

str1 = "BACGTCAGTCAGTCAGTCAGTACGTACGTACGTACGTCAGTCAGTCAGT" * 4
str2 = "TACGTCAGTCAGTCAGTCAGTACGTTACGTACGTACAGTCAGTCAGTCG" * 4

_t0 = time.perf_counter()
res = lcs(str1, str2)
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(res))
"""
    },
    {
        "id": "radix_sort_1000",
        "name": "Radix Sort (1000 numbers)",
        "category": "Linear-Time Sorting",
        "rdy": """
def counting_sort_digit(arr, exp):
    n = len(arr)
    output = []
    count = []
    for i in range(0, 10):
        count.append(0)
    for i in range(0, n):
        output.append(0)

    for i in range(0, n):
        digit = int((arr[i] / exp)) % 10
        count[digit] = count[digit] + 1

    for i in range(1, 10):
        count[i] = count[i] + count[i - 1]

    i = n - 1
    while i >= 0:
        digit = int((arr[i] / exp)) % 10
        output[count[digit] - 1] = arr[i]
        count[digit] = count[digit] - 1
        i = i - 1

    for i in range(0, n):
        arr[i] = output[i]

def radix_sort(arr):
    if len(arr) <= 1:
        return arr
    max_val = arr[0]
    for x in arr:
        if x > max_val:
            max_val = x
    exp = 1
    while int(max_val / exp) > 0:
        counting_sort_digit(arr, exp)
        exp = exp * 10
    return arr

nums = []
for i in range(0, 1000):
    nums.append((i * 104729) % 1000000)

_t0 = clock()
res = radix_sort(nums)
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(res[0]))
""",
        "py": """
import time
def counting_sort_digit(arr, exp):
    n = len(arr)
    output = [0] * n
    count = [0] * 10

    for i in range(0, n):
        digit = (arr[i] // exp) % 10
        count[digit] += 1

    for i in range(1, 10):
        count[i] += count[i - 1]

    i = n - 1
    while i >= 0:
        digit = (arr[i] // exp) % 10
        output[count[digit] - 1] = arr[i]
        count[digit] -= 1
        i -= 1

    for i in range(0, n):
        arr[i] = output[i]

def radix_sort(arr):
    if len(arr) <= 1:
        return arr
    max_val = max(arr)
    exp = 1
    while max_val // exp > 0:
        counting_sort_digit(arr, exp)
        exp *= 10
    return arr

nums = []
for i in range(0, 1000):
    nums.append((i * 104729) % 1000000)

_t0 = time.perf_counter()
res = radix_sort(nums)
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(res[0]))
"""
    },
    {
        "id": "kadane_max_sum",
        "name": "Kadane's Max Subarray (500k items)",
        "category": "Linear Scan DP",
        "rdy": """
def max_subarray(arr):
    if len(arr) == 0:
        return 0
    max_so_far = arr[0]
    curr_max = arr[0]
    for i in range(1, len(arr)):
        x = arr[i]
        if x > curr_max + x:
            curr_max = x
        else:
            curr_max = curr_max + x
        if curr_max > max_so_far:
            max_so_far = curr_max
    return max_so_far

data = []
for i in range(0, 500000):
    data.append((i * 17 % 101) - 50)

_t0 = clock()
res = max_subarray(data)
_t1 = clock()
print("RUDY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(res))
""",
        "py": """
import time
def max_subarray(arr):
    if len(arr) == 0:
        return 0
    max_so_far = arr[0]
    curr_max = arr[0]
    for i in range(1, len(arr)):
        x = arr[i]
        if x > curr_max + x:
            curr_max = x
        else:
            curr_max = curr_max + x
        if curr_max > max_so_far:
            max_so_far = curr_max
    return max_so_far

data = []
for i in range(0, 500000):
    data.append((i * 17 % 101) - 50)

_t0 = time.perf_counter()
res = max_subarray(data)
_t1 = time.perf_counter()
print("PY_INTERNAL_TIME:" + str(_t1 - _t0))
print("RESULT:" + str(res))
"""
    }
]

def parse_output(stdout_str, time_tag):
    internal_time = None
    result = None
    for line in stdout_str.splitlines():
        line = line.strip()
        if line.startswith(time_tag + ":"):
            try:
                internal_time = float(line.split(":", 1)[1])
            except ValueError:
                pass
        elif line.startswith("RESULT:"):
            result = line.split(":", 1)[1]
    return internal_time, result

def run_cmd(cmd, script_content, suffix, time_tag):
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
        wall_time = t1 - t0

        if proc.returncode != 0:
            return None, None, None, proc.stderr.strip()
        
        internal_time, result = parse_output(proc.stdout, time_tag)
        return wall_time, internal_time, result, proc.stdout.strip()
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def main():
    rounds = 5
    print("=" * 105)
    print("                      RUDYLANG vs CPYTHON BENCHMARK SUITE")
    print("=" * 105)
    print(f"Rudy Binary       : {RUDY_EXE}")
    print(f"Python Binary     : {PYTHON_EXE}")
    print(f"Sampling Rounds   : {rounds} iterations per test (median taken)")
    
    # Versions
    rudy_ver_proc = subprocess.run([RUDY_EXE, "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    rudy_ver = rudy_ver_proc.stdout.strip() or rudy_ver_proc.stderr.strip()
    py_ver = sys.version.split()[0]
    print(f"Rudy Release      : {rudy_ver}")
    print(f"CPython Release   : {py_ver}")
    print("=" * 105)

    results = []

    for b in BENCHMARKS:
        print(f"[*] Benchmark: {b['name']} [{b['category']}]")
        
        # Run Rudy
        rudy_wall_times = []
        rudy_internal_times = []
        rudy_res = None
        for _ in range(rounds):
            wall, internal, res, raw = run_cmd(RUDY_EXE, b['rdy'], ".rdy", "RUDY_INTERNAL_TIME")
            if wall is None:
                print(f"    [!] Rudy execution error: {raw}")
                break
            rudy_wall_times.append(wall)
            if internal is not None:
                rudy_internal_times.append(internal)
            rudy_res = res

        # Run Python
        py_wall_times = []
        py_internal_times = []
        py_res = None
        for _ in range(rounds):
            wall, internal, res, raw = run_cmd(PYTHON_EXE, b['py'], ".py", "PY_INTERNAL_TIME")
            if wall is None:
                print(f"    [!] Python execution error: {raw}")
                break
            py_wall_times.append(wall)
            if internal is not None:
                py_internal_times.append(internal)
            py_res = res

        if not rudy_wall_times or not py_wall_times:
            print(f"    Skipping {b['id']} due to error.\n")
            continue

        rudy_wall_med = statistics.median(rudy_wall_times)
        py_wall_med = statistics.median(py_wall_times)
        
        rudy_int_med = statistics.median(rudy_internal_times) if rudy_internal_times else rudy_wall_med
        py_int_med = statistics.median(py_internal_times) if py_internal_times else py_wall_med

        int_speedup = py_int_med / rudy_int_med if rudy_int_med > 0 else 0
        wall_speedup = py_wall_med / rudy_wall_med if rudy_wall_med > 0 else 0
        is_correct = (rudy_res is not None and py_res is not None and rudy_res == py_res)

        results.append({
            "name": b["name"],
            "category": b["category"],
            "rudy_internal_ms": rudy_int_med * 1000.0,
            "py_internal_ms": py_int_med * 1000.0,
            "rudy_wall_ms": rudy_wall_med * 1000.0,
            "py_wall_ms": py_wall_med * 1000.0,
            "int_speedup": int_speedup,
            "wall_speedup": wall_speedup,
            "correct": is_correct,
            "result_val": rudy_res
        })

        faster_txt = f"Rudy {int_speedup:.2f}x faster" if int_speedup >= 1.0 else f"Python {(1.0/int_speedup):.2f}x faster"
        print(f"    Computation : Rudy {rudy_int_med*1000:6.2f} ms | Python {py_int_med*1000:6.2f} ms => {faster_txt} [Verified: {is_correct}]")

    print("\n" + "=" * 108)
    print("                                   SUMMARY BENCHMARK REPORT TABLE")
    print("=" * 108)
    print(f"{'Workload / Benchmark':<40} | {'Rudy (ms)':<10} | {'Python (ms)':<11} | {'VM Throughput':<18} | {'Verified':<8}")
    print("-" * 108)
    for r in results:
        comp_str = f"{r['int_speedup']:.2f}x Rudy faster" if r['int_speedup'] >= 1.0 else f"{1.0/r['int_speedup']:.2f}x Py faster"
        print(f"{r['name']:<40} | {r['rudy_internal_ms']:>9.2f}  | {r['py_internal_ms']:>10.2f}  | {comp_str:<18} | {'PASS' if r['correct'] else 'FAIL'}")
    print("=" * 108)

    if results:
        geomean = 1.0
        for r in results:
            geomean *= r['int_speedup']
        geomean = geomean ** (1.0 / len(results))
        print(f"\n>> GEOMETRIC MEAN (Pure VM Throughput): Rudy executes at {geomean:.2f}x the speed of CPython {py_ver}")

if __name__ == "__main__":
    main()
