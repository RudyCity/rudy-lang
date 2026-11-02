"""M8-A repr dispatch and M6-A set->list parity, native Rudy vs CPython."""
import pathlib
import subprocess
import sys
import unittest

ROOT=pathlib.Path(__file__).resolve().parents[2]
RUDY=ROOT/"build"/"Release"/"rudy.exe"

SAMPLES=[
 ("repr_distinct", "class P:\n    def __str__(self): return 'str_p'\n    def __repr__(self): return 'repr_p'\np=P()\nprint(str(p), repr(p))"),
 ("repr_only", "class P:\n    def __repr__(self): return 'R'\np=P()\nprint(str(p),repr(p))"),
 ("repr_invalid_type", "class P:\n    def __repr__(self): return 1\ntry:\n    repr(P())\nexcept TypeError:\n    print('type')"),
 ("set_list_conversion","print(sorted(list({3,1,2})),sorted(list(set())))"),
 ("set_union_intersection","s1={1,2};s2={2,3}\nprint(sorted(list(s1|s2)),sorted(list(s1&s2)))"),
 ("set_empty_intersection","print(sorted(list({1,2}&{3})))")
]
class ReprSetParity(unittest.TestCase):
    def test_against_cpython(self):
        for name,source in SAMPLES:
            with self.subTest(name=name):
                cp=subprocess.run([sys.executable,"-c",source],capture_output=True,encoding="utf-8",errors="replace")
                rd=subprocess.run([str(RUDY),"--python","-c",source],capture_output=True,encoding="utf-8",errors="replace")
                self.assertEqual((cp.returncode,cp.stdout),(rd.returncode,rd.stdout),
                    f"{name} cp={cp.stderr!r} rudy={rd.stderr!r}")

if __name__=="__main__":
    unittest.main()
