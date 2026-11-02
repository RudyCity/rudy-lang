"""M6-B Python identity operators distinguish object identity from equality."""
import pathlib
import subprocess
import sys
import unittest

ROOT=pathlib.Path(__file__).resolve().parents[2]
RUDY=ROOT/"build"/"Release"/"rudy.exe"

SOURCES=[
 ("mutable_alias","a=[1];b=a;c=[1];print(a is b,a is c,a is not c,a==c)"),
 ("dict_alias","a={1:2};b=a;c={1:2};print(a is b,a is not c,a==c)"),
 ("chained_identity","a=[1];b=a;c=[1];print(a is b is not c)"),
 ("singletons","print(True is True,False is None,None is None)"),
 ("not_equal_vs_identity","a=[1];b=[1];print(a is b,a==b)")
]
class PythonIdentityParity(unittest.TestCase):
    def test_identity(self):
        for name,source in SOURCES:
            with self.subTest(name=name):
                cp=subprocess.run([sys.executable,"-c",source],capture_output=True,encoding="utf-8",errors="replace")
                rd=subprocess.run([str(RUDY),"--python","-c",source],capture_output=True,encoding="utf-8",errors="replace")
                self.assertEqual((cp.returncode,cp.stdout),(rd.returncode,rd.stdout),
                                 f"{name}: cp={cp.stderr!r}, rudy={rd.stderr!r}")

if __name__=="__main__":
    unittest.main()
