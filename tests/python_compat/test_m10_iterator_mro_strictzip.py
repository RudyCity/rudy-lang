"""M10 safety regression: dictionary/set mutation, Python object root MRO,
and strict zip exception unwinding, against CPython.
"""
from pathlib import Path
import subprocess,sys,unittest
RUDY=Path(__file__).resolve().parents[2]/"build"/"Release"/"rudy.exe"
CASES=[
("zip_equal","print(list(zip([1,2],[3,4],strict=True)))"),
("zip_shorter","try:\n print(list(zip([1,2],[3],strict=True)))\nexcept ValueError:\n print('shorter')"),
("zip_longer","try:\n print(list(zip([1],[3,4],strict=True)))\nexcept ValueError:\n print('longer')"),
("zip_next_shorter","z=zip([1,2],[3],strict=True); print(next(z))\ntry:\n print(next(z))\nexcept ValueError:\n print('caught')"),
("zip_strict_false","print(list(zip([1,2],[3],strict=False)))"),
("zip_empty_strict","print(list(zip(strict=True)))"),
("zip_invalid_keyword","try:\n zip([1],unknown=True)\nexcept TypeError:\n print('bad kw')"),
("dict_iter_increase","d={1:2,3:4};it=iter(d);print(next(it));d[5]=6\ntry:\n print(next(it))\nexcept RuntimeError:\n print('mutated')"),
("dict_iter_delete","d={1:2,3:4};it=iter(d);print(next(it));del d[3]\ntry:\n print(next(it))\nexcept RuntimeError:\n print('mutated')"),
("dict_value_update","d={1:2,3:4};it=iter(d);d[1]=8\nprint(list(it))"),
("object_root","class A:pass\nprint([c.__name__ for c in A.__mro__])"),
("object_explicit","class A(object):pass\nprint([c.__name__ for c in A.__mro__])"),
("object_diamond","class A:pass\nclass B(A):pass\nclass C(A):pass\nclass D(B,C):pass\nprint([c.__name__ for c in D.__mro__])"),
("object_identity","class A:pass\nprint(A.__mro__[-1] is object)"),
]
class M10Correctness(unittest.TestCase):
    def test_cpython_native_parity(self):
        for name,src in CASES:
            with self.subTest(case=name):
                cp=subprocess.run([sys.executable,"-c",src],capture_output=True,text=True,errors="replace")
                rd=subprocess.run([str(RUDY),"--python","-c",src],capture_output=True,text=True,errors="replace")
                self.assertEqual((rd.returncode,rd.stdout),(cp.returncode,cp.stdout),
                                 f"{name}: CP={cp.stderr!r}; Rudy={rd.stderr!r}")
if __name__=="__main__":unittest.main()
