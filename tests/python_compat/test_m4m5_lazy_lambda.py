"""M4/M5 native CPython parity for lambda defaults and lazy map/filter."""
from pathlib import Path
import subprocess
import sys
import unittest

RUDY=Path(__file__).resolve().parents[2]/"build"/"Release"/"rudy.exe"

class LazyMapAndLambdaParity(unittest.TestCase):
    def test_lambda_and_map_filter(self):
        sources=[
            "f=lambda a,b,c=1:a+b+c\nprint(f(2,3),f(2,3,4))",
            "f=lambda x=None:x\nprint(f(),f(3))",
            "print(list(map(lambda x:x*2, filter(lambda x:x>1,[1,2,3]))))",
            "m=map(lambda x:x*3,[1,2,3])\nprint(next(m),next(m),list(m))",
            "f=filter(lambda x:x%2,[1,2,3,4])\nprint(next(f),list(f))",
            "f=filter(None,[None,0,1,'',2])\nprint(list(f))",
            "print(type(map(lambda x:x,[1])).__name__,type(filter(None,[1])).__name__)",
            "m=map(lambda x:x*2,[])\nprint(next(m,'done'),list(m))",
        ]
        for src in sources:
            with self.subTest(src=src):
                expected=subprocess.run([sys.executable,"-c",src],capture_output=True,text=True,errors="replace")
                actual=subprocess.run([str(RUDY),"--python","-c",src],capture_output=True,text=True,errors="replace")
                self.assertEqual((actual.returncode, actual.stdout),(expected.returncode,expected.stdout),
                   f"source={src!r}\nexpected stderr={expected.stderr}\nactual stderr={actual.stderr}")

if __name__=="__main__":
    unittest.main()
