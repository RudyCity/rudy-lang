"""M17 PEP 654 per-handler raised-exception aggregation and continued dispatch."""
from pathlib import Path
import os,subprocess,unittest
ROOT=Path(__file__).resolve().parents[2]
RUDY=ROOT/"build"/"Release"/"rudy.exe"
ORACLE=Path(os.environ.get("RUDY_CPYTHON315_ORACLE",r"C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe"))
CASES=[
("continue_after_throw","try:\n try:\n  raise ExceptionGroup('x',[ValueError('v'),TypeError('t')])\n except* ValueError as e:\n  print('value')\n  raise RuntimeError('r')\n except* TypeError as e:\n  print('type')\nexcept BaseException as e:\n print('outer',type(e).__name__)"),
("two_handlers_raise","try:\n try:\n  raise ExceptionGroup('x',[ValueError('v'),TypeError('t')])\n except* ValueError:\n  raise LookupError('l')\n except* TypeError:\n  raise RuntimeError('r')\nexcept BaseException as e:\n print(type(e).__name__,len(e.exceptions),type(e.exceptions[0]).__name__,type(e.exceptions[1]).__name__)"),
("raise_and_unmatched","try:\n try:\n  raise ExceptionGroup('x',[ValueError('v'),TypeError('t')])\n except* ValueError:\n  raise RuntimeError('r')\nexcept BaseException as e:\n print(type(e).__name__,len(e.exceptions))"),
("raise_in_second","try:\n try:\n  raise ExceptionGroup('x',[ValueError('v'),TypeError('t')])\n except* ValueError:\n  print('first')\n except* TypeError:\n  raise RuntimeError('second')\nexcept RuntimeError as e:\n print('outer')"),
("raise_and_finally","try:\n try:\n  raise ExceptionGroup('x',[ValueError('v')])\n except* ValueError:\n  print('handler')\n  raise RuntimeError('r')\n finally:\n  print('finally')\nexcept RuntimeError:\n print('caught')"),
("raise_second_and_finally","try:\n try:\n  raise ExceptionGroup('x',[ValueError('v'),TypeError('t')])\n except* ValueError:\n  print('first')\n except* TypeError:\n  print('second')\n  raise RuntimeError('r')\n finally:\n  print('final')\nexcept RuntimeError:\n print('caught')"),
("raise_none_var","try:\n try:\n  raise ExceptionGroup('x',[ValueError('v'),TypeError('t')])\n except* ValueError:\n  raise RuntimeError('r')\n except* TypeError:\n  print('matched')\nexcept RuntimeError:\n print('caught')"),
("no_match_before_raise","try:\n try:\n  raise ExceptionGroup('x',[ValueError('v')])\n except* TypeError:\n  print('nope')\n except* ValueError:\n  raise RuntimeError('r')\nexcept RuntimeError:\n print('caught')"),
("handler_internal_catch","try:\n raise ExceptionGroup('x',[ValueError('v'),TypeError('t')])\nexcept* ValueError:\n try:\n  raise RuntimeError('r')\n except RuntimeError:\n  print('handled-in-handler')\nexcept* TypeError:\n print('type-ok')"),
]
class M17RaisedHandlerParity(unittest.TestCase):
 def test_cpython315(self):
  if not ORACLE.is_file(): self.skipTest("Pinned CPython 3.15.2 missing")
  for name,src in CASES:
   with self.subTest(case=name):
    cp=subprocess.run([str(ORACLE),"-c",src],capture_output=True,encoding="utf-8",errors="replace")
    rd=subprocess.run([str(RUDY),"--python","-c",src],capture_output=True,encoding="utf-8",errors="replace")
    self.assertEqual((cp.returncode,cp.stdout),(rd.returncode,rd.stdout),f"{name}\nCP:{cp.stderr[:250]}\nRD:{rd.stderr[:250]}")
if __name__=="__main__":unittest.main()
