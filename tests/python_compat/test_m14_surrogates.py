"""M14 surrogate string literal parity against pinned CPython 3.15.2.

Escaped isolated surrogates are valid CPython str codepoints. Raw malformed UTF-8
bytes and source text remain rejected; this suite tests internal literal usage.
"""
from pathlib import Path
import os,subprocess,unittest
ROOT=Path(__file__).resolve().parents[2]
RUDY=ROOT/"build"/"Release"/"rudy.exe"
ORACLE=Path(os.environ.get("RUDY_CPYTHON315_ORACLE",r"C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe"))
CASES=[
 ("surrogate_low",r"print(repr('\udc00'))"),
 ("surrogate_high",r"print(repr('\ud800'))"),
 ("surrogate_end",r"print(repr('\udfff'))"),
 ("surrogate_len",r"s='\ud800\udfff';print(len(s),repr(s))"),
 ("surrogate_index",r"s='\ud800x\udfff';print(repr(s[0]),repr(s[1]),repr(s[-1]))"),
 ("surrogate_slice",r"s='z\ud800x\udfff';print(repr(s[1:3]),repr(s[-2:]))"),
 ("surrogate_concat",r"s='\ud800';print(repr('a'+s+'b'))"),
 ("surrogate_equal",r"a='\ud800';b='\ud800';c='\ud801';print(a==b,a!=c)"),
 ("surrogate_list",r"s=['\ud800','\udfff'];print(repr(s[0]),repr(s[1]))"),
 ("surrogate_pair",r"s='\ud83d\ude00';print(len(s),repr(s))"),
 ("unicode_nonbmp",r"s='\U0001f600';print(len(s),repr(s))"),
 ("surrogate_hash",r"a='\ud800';b='\ud800';d={a:7};print(a==b,d[b])"),
]
class M14SurrogateParity(unittest.TestCase):
 def test_oracle(self):
  if not ORACLE.is_file():self.skipTest("Pinned CPython 3.15.2 oracle not installed")
  for name,src in CASES:
   with self.subTest(case=name):
    cp=subprocess.run([str(ORACLE),"-c",src],capture_output=True,text=True,errors="replace")
    rd=subprocess.run([str(RUDY),"--python","-c",src],capture_output=True,text=True,errors="replace")
    self.assertEqual((cp.returncode,cp.stdout),(rd.returncode,rd.stdout),f"{name}\nCP:{cp.stderr}\nRD:{rd.stderr}")
if __name__=="__main__":unittest.main()
