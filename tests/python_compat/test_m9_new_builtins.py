"""Native sentinel/frozendict parity to CPython 3.15.2; no Python bridge."""
from pathlib import Path
import subprocess, sys, unittest
RUDY=Path(__file__).resolve().parents[2]/"build"/"Release"/"rudy.exe"
# These features are new in CPython 3.15; the host Python may be 3.11.
ORACLE=Path(r"C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe")
class Py315Objects(unittest.TestCase):
 def test_features(self):
  if not ORACLE.is_file():
   self.skipTest("Pinned CPython 3.15.2 oracle is unavailable")
  srcs=[
   "a=sentinel('x');b=sentinel('x');print(type(a).__name__,repr(a),a is b,bool(a))",
   "a=sentinel('x');print(a is a,a == a)",
   "f=frozendict({'a':1});print(type(f).__name__,repr(f),f['a'])",
   "x=frozendict((('a',1),('b',2)));print(x['a'],x['b'],len(x))",
   "f=frozendict({'a':1})\ntry:\n f['b']=2\nexcept TypeError:\n print('caught')",
   "f=frozendict({'a':1});d=dict(f);d['b']=2\nprint(len(f),len(d),d['b'])",
  ]
  for src in srcs:
   with self.subTest(src=src):
    a=subprocess.run([str(ORACLE),"-c",src],capture_output=True,text=True,errors="replace")
    b=subprocess.run([str(RUDY),"--python","-c",src],capture_output=True,text=True,errors="replace")
    self.assertEqual((a.returncode,a.stdout),(b.returncode,b.stdout),f"CPython {a.stderr}\nRudy {b.stderr}")
if __name__=="__main__": unittest.main()
