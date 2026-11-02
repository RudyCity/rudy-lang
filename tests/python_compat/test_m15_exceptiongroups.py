"""M15 native ExceptionGroup flat/nested splitting and except-star parity.
Compare directly with the pinned CPython 3.15.2 executable.
"""
from pathlib import Path
import os,subprocess,unittest
ROOT=Path(__file__).resolve().parents[2]
RUDY=ROOT/"build"/"Release"/"rudy.exe"
ORACLE=Path(os.environ.get("RUDY_CPYTHON315_ORACLE",r"C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe"))
CASES=[
("group_ctor","e=ExceptionGroup('x',[ValueError('v')]);print(type(e).__name__,len(e.exceptions),type(e.exceptions).__name__,e.message)"),
("group_ctor_tuple","e=ExceptionGroup('x',(ValueError('v'),));print(type(e.exceptions).__name__,len(e.exceptions))"),
("group_ctor_invalid","try:\n e=ExceptionGroup('x',[1])\nexcept ValueError:\n print('invalid')"),
("group_ctor_empty","try:\n e=ExceptionGroup('x',[])\nexcept ValueError:\n print('empty')"),
("group_simple","try:\n raise ExceptionGroup('x',[ValueError('v')])\nexcept* ValueError as e:\n print(type(e).__name__,len(e.exceptions))"),
("group_mixed","try:\n raise ExceptionGroup('x',[ValueError('v'),TypeError('t')])\nexcept* ValueError as e:\n print('values',len(e.exceptions))\nexcept* TypeError as e:\n print('types',len(e.exceptions))"),
("group_unmatched","try:\n try:\n  raise ExceptionGroup('x',[ValueError('v'),TypeError('t')])\n except* ValueError as e:\n  print('values',len(e.exceptions))\nexcept ExceptionGroup as e:\n print('remaining',len(e.exceptions),type(e.exceptions[0]).__name__)"),
("group_no_match","try:\n try:\n  raise ExceptionGroup('x',[ValueError('v')])\n except* TypeError as e:\n  print('wrong')\nexcept ExceptionGroup as e:\n print('unmatched',len(e.exceptions))"),
("group_plain","try:\n raise ValueError('v')\nexcept* ValueError as e:\n print(type(e).__name__,len(e.exceptions))"),
("group_plain_no_match","try:\n try:\n  raise TypeError('v')\n except* ValueError as e:\n  print('wrong')\nexcept TypeError:\n print('caught')"),
("group_no_var","try:\n raise ExceptionGroup('x',[ValueError('v')])\nexcept* ValueError:\n print('caught')"),
("group_tuple_types","try:\n raise ExceptionGroup('x',[ValueError('v'),TypeError('t')])\nexcept* (ValueError,TypeError) as e:\n print('both',len(e.exceptions))"),
("group_nested_full","try:\n raise ExceptionGroup('x',[ExceptionGroup('inner',[ValueError('v')])])\nexcept* ValueError as e:\n print('nested',len(e.exceptions),len(e.exceptions[0].exceptions))"),
("group_nested_partial","try:\n raise ExceptionGroup('x',[ExceptionGroup('inner',[ValueError('v'),TypeError('t')])])\nexcept* ValueError as e:\n print('nested matched',len(e.exceptions[0].exceptions))\nexcept* TypeError as e:\n print('nested remainder',len(e.exceptions[0].exceptions))"),
("group_two_full","try:\n raise ExceptionGroup('x',[ValueError('a'),ValueError('b')])\nexcept* ValueError as e:\n print('both',len(e.exceptions))"),
("group_subgroup_api","e=ExceptionGroup('x',[ValueError('v'),TypeError('t')]); print(len(e.subgroup(ValueError).exceptions))"),
("group_split_api","e=ExceptionGroup('x',[ValueError('v'),TypeError('t')]); a,b=e.split(ValueError);print(len(a.exceptions),len(b.exceptions))"),
("group_split_no_match","e=ExceptionGroup('x',[ValueError('v')]);a,b=e.split(TypeError);print(a is None,b is e)"),
("group_split_all_match","e=ExceptionGroup('x',[ValueError('v')]);a,b=e.split(ValueError);print(a is e,b is None)"),
("group_split_nested","e=ExceptionGroup('x',[ExceptionGroup('inner',[ValueError('v'),TypeError('t')])]);a,b=e.split(ValueError);print(len(a.exceptions[0].exceptions),len(b.exceptions[0].exceptions))"),
("group_split_tuple_selector","e=ExceptionGroup('x',[ValueError('v'),TypeError('t')]);a,b=e.split((ValueError,TypeError));print(len(a.exceptions),b is None)"),
('group_finally_done',"try:\n raise ExceptionGroup('x',[ValueError('v')])\nexcept* ValueError:\n print('caught')\nfinally:\n print('finally')"),
('group_finally_unhandled',"try:\n try:\n  raise ExceptionGroup('x',[ValueError('v'),TypeError('t')])\n except* ValueError:\n  print('values')\n finally:\n  print('finally')\nexcept ExceptionGroup as e:\n print('remaining',len(e.exceptions))"),
]
class M15ExceptionGroupParity(unittest.TestCase):
 def test_cpython315(self):
  if not ORACLE.is_file():self.skipTest("Pinned CPython 3.15.2 oracle is missing")
  for name,src in CASES:
   with self.subTest(case=name):
    cp=subprocess.run([str(ORACLE),"-c",src],capture_output=True,text=True,errors="replace")
    rd=subprocess.run([str(RUDY),"--python","-c",src],capture_output=True,text=True,errors="replace")
    self.assertEqual((cp.returncode,cp.stdout),(rd.returncode,rd.stdout),f"{name}\nCP:{cp.stderr}\nRD:{rd.stderr}")
if __name__=="__main__":unittest.main()
