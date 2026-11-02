"""PEP 695 / PEP 810 core subset compared to pinned CPython 3.15.2."""
from pathlib import Path
import subprocess
import unittest

ROOT=Path(__file__).resolve().parents[2]
RUDY=ROOT/"build"/"Release"/"rudy.exe"
ORACLE=Path(r"C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe")

class Py315AliasAndLazyImport(unittest.TestCase):
    def test_alias_lazy_import(self):
        if not ORACLE.is_file():
            self.skipTest("CPython 3.15.2 oracle missing")
        cases=[
            "type MyInt = int\nprint(type(MyInt).__name__,MyInt.__name__)",
            "type Alias = Later\nLater=[7,8]\nprint(Alias.__name__, Alias.__value__)",
            "type T = 1/0\nprint(T.__name__)",
            "type T = 1/0\ntry:\n print(T.__value__)\nexcept ZeroDivisionError:\n print('caught')",
            "type V = [1,2]\nprint(V.__value__ is V.__value__)",
            "type V = int\nprint(V.__type_params__)",
            "lazy import math\nprint(math.sqrt(16))",
            "lazy import math as m\nprint(m.sqrt(9))",
            "lazy import imaginary_missing_module_983\nprint('not_loaded')",
            "lazy import math\ns = math.sqrt\nprint(s(25))",
            "lazy import math\nprint(type(math).__name__)",
        ]
        for code in cases:
            with self.subTest(code=code):
                a=subprocess.run([str(ORACLE),"-c",code],capture_output=True,encoding="utf-8",errors="replace")
                b=subprocess.run([str(RUDY),"--python","-c",code],capture_output=True,encoding="utf-8",errors="replace")
                self.assertEqual((a.returncode,a.stdout),(b.returncode,b.stdout),
                                 f"CPython={a.stderr!r}, Rudy={b.stderr!r}")
if __name__ == "__main__":
    unittest.main()
