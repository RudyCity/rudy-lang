"""Native class MRO introspection and tuple slicing against CPython."""
import sys, unittest, subprocess
from pathlib import Path
RUDY=Path(__file__).resolve().parents[2]/"build"/"Release"/"rudy.exe"

class MroAndTupleParity(unittest.TestCase):
  def test_cases(self):
    tests=[
      "class A: pass\nclass B(A): pass\nprint([c.__name__ for c in B.__mro__[:2]])",
      "class A: pass\nclass B(A): pass\nclass C(B): pass\nprint([x.__name__ for x in C.__mro__[:3]])",
      "print((1,2,3,4)[::-1],(1,2,3,4)[::2],(1,2,3,4)[1:3])",
      "print((1,2,3,4)[-1:0:-2],(1,2,3,4)[:999])",
    ]
    for src in tests:
      with self.subTest(src=src):
        a=subprocess.run([sys.executable,"-c",src],capture_output=True,text=True,errors="replace")
        b=subprocess.run([str(RUDY),"--python","-c",src],capture_output=True,text=True,errors="replace")
        self.assertEqual((a.returncode,a.stdout),(b.returncode,b.stdout),f"cp={a.stderr}\nrudy={b.stderr}")

if __name__=="__main__":unittest.main()
