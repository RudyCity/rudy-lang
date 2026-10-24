# py_method_call_poly.py - CPython twin of method_call_poly.rdy
class A:
    def m(self):
        return 1

class B:
    def m(self):
        return 2

class C:
    def m(self):
        return 3

a = A()
b = B()
c = C()

import time

start = time.time()

total = 0
for i in range(333334):
    total = total + a.m()
    total = total + b.m()
    total = total + c.m()

elapsed = time.time() - start

print("result =", total)
print("elapsed_ms =", elapsed * 1000.0)
