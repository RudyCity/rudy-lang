"""M7-A Python local binding semantics: missing local is not None."""
import pathlib
import subprocess
import sys
import unittest

ROOT=pathlib.Path(__file__).resolve().parents[2]
RUDY=ROOT/"build"/"Release"/"rudy.exe"

class UnboundLocalParity(unittest.TestCase):
    def test_local_binding(self):
        samples=[
          ("read_before_late_assignment",
           "x = 10\ndef f():\n    print(x)\n    x = 20\ntry:\n    f()\nexcept UnboundLocalError:\n    print('unbound')\n"),
          ("local_assigned",
           "def f():\n    x = 20\n    return x\nprint(f())\n"),
          ("local_none_valid",
           "def f():\n    x = None\n    return x\nprint(f())\n"),
          ("conditional_not_assigned",
           "def f():\n    if False:\n        x = 3\n    return x\ntry:\n    f()\nexcept UnboundLocalError:\n    print('caught')\n"),
          ("global_declared",
           "x = 10\ndef f():\n    global x\n    print(x)\n    x = 20\nf()\nprint(x)\n"),
          ("function_exception_subtype",
           "def f():\n    print(x)\n    x = 3\ntry:\n    f()\nexcept NameError:\n    print('name caught')\n"),
          ("closure_assigned",
           "def outer():\n    x = 11\n    def inner():\n        return x\n    return inner()\nprint(outer())\n"),
        ]
        for name,source in samples:
            with self.subTest(name=name):
                a=subprocess.run([sys.executable,"-c",source],encoding="utf-8",errors="replace",capture_output=True)
                b=subprocess.run([str(RUDY),"--python","-c",source],encoding="utf-8",errors="replace",capture_output=True)
                self.assertEqual((a.returncode,a.stdout),(b.returncode,b.stdout),
                                 f"sample={name} cp={a.stderr!r} rudy={b.stderr!r}")

if __name__=="__main__":
    unittest.main()
