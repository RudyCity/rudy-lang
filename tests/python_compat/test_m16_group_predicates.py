"""M16 predicate-based ExceptionGroup subgroup/split parity, pinned CPython 3.15.2."""
from pathlib import Path
import os,subprocess,unittest
ROOT=Path(__file__).resolve().parents[2]
RUDY=ROOT/"build"/"Release"/"rudy.exe"
ORACLE=Path(os.environ.get("RUDY_CPYTHON315_ORACLE",r"C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe"))
CASES=[
("predicate_subgroup","e=ExceptionGroup('x',[ValueError('v'),TypeError('t')]);print(len(e.subgroup(lambda x:isinstance(x,ValueError)).exceptions))"),
("predicate_split","e=ExceptionGroup('x',[ValueError('v'),TypeError('t')]);a,b=e.split(lambda x:isinstance(x,ValueError));print(len(a.exceptions),len(b.exceptions))"),
("predicate_nested","e=ExceptionGroup('x',[ExceptionGroup('inner',[ValueError('v'),TypeError('t')])]);a,b=e.split(lambda x:isinstance(x,ValueError));print(len(a.exceptions[0].exceptions),len(b.exceptions[0].exceptions))"),
("predicate_none","e=ExceptionGroup('x',[ValueError('v')]);print(e.subgroup(lambda x:False) is None)"),
("predicate_whole","e=ExceptionGroup('x',[ValueError('v')]);print(e.subgroup(lambda x:isinstance(x,ExceptionGroup)) is e)"),
("predicate_truthy","e=ExceptionGroup('x',[ValueError('v'),TypeError('t')]);print(len(e.subgroup(lambda x:1 if isinstance(x,ValueError) else 0).exceptions))"),
("predicate_exception","e=ExceptionGroup('x',[ValueError('v')])\ndef bad(x):\n raise RuntimeError('predicate')\ntry:\n e.subgroup(bad)\nexcept RuntimeError:\n print('caught')"),
]
class M16PredicateParity(unittest.TestCase):
 def test_cpython315(self):
  if not ORACLE.is_file():self.skipTest("Pinned CPython 3.15.2 oracle missing")
  for name,src in CASES:
   with self.subTest(case=name):
    cp=subprocess.run([str(ORACLE),"-c",src],capture_output=True,text=True,errors="replace")
    rd=subprocess.run([str(RUDY),"--python","-c",src],capture_output=True,text=True,errors="replace")
    self.assertEqual((cp.returncode,cp.stdout),(rd.returncode,rd.stdout),f"{name}\nCP:{cp.stderr}\nRD:{rd.stderr}")
if __name__=="__main__":unittest.main()
