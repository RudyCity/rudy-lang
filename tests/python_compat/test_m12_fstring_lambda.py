"""M12 f-string debug and lambda bare-star keyword-only parity."""
from pathlib import Path
import subprocess,sys,unittest
RUDY=Path(__file__).resolve().parents[2]/"build"/"Release"/"rudy.exe"
CASES=[
("fstring_debug","a=7\nprint(f'{a=}')"),
("fstring_debug_repr","x='hi'\nprint(f'{x=}')"),
("fstring_spaces","a=7\nprint(f'{a = }')"),
("fstring_multiple","a=7;b=8\nprint(f'{a=}; {b=}')"),
("fstring_literal_prefix","a=7\nprint(f'value: {a=}')"),
("fstring_comparison","a=7;b=7\nprint(f'{a==b}')"),
("lambda_default_kwonly","f=lambda a,*,b=2:a+b\nprint(f(3))"),
("lambda_override_kwonly","f=lambda a,*,b=2:a+b\nprint(f(3,b=4))"),
("lambda_keyword_only_required","f=lambda a,*,b:a+b\nprint(f(3,b=4))"),
("lambda_keyword_only_default_a","f=lambda a=1,*,b=2:a+b\nprint(f(b=4))"),
("lambda_keyword_only_nontrailing","f=lambda a,*,b=2,c:a+b+c\nprint(f(3,c=4))"),
("lambda_keyword_only_reject_pos","f=lambda a,*,b=2:a+b\ntry:\n print(f(3,4))\nexcept TypeError:\n print('rejected')"),
("lambda_keyword_only_missing","f=lambda a,*,b:a+b\ntry:\n print(f(3))\nexcept TypeError:\n print('missing')"),
("lambda_keyword_only_only","f=lambda *,a=2:a*3\nprint(f(),f(a=4))"),
]
class M12SyntaxParity(unittest.TestCase):
 def test_cases(self):
  for name,src in CASES:
   with self.subTest(case=name):
    cp=subprocess.run([sys.executable,"-c",src],capture_output=True,encoding="utf-8",errors="replace")
    rd=subprocess.run([str(RUDY),"--python","-c",src],capture_output=True,encoding="utf-8",errors="replace")
    self.assertEqual((cp.returncode,cp.stdout),(rd.returncode,rd.stdout),f"{name}: CP={cp.stderr!r} Rudy={rd.stderr!r}")
if __name__=="__main__":unittest.main()
