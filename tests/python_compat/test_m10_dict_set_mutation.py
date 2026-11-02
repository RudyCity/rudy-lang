"""Native dictionary/set mutation guards compared to actual CPython execution.

A changing collection must raise, while replacing an existing dictionary value
(with unchanged size) must not. Tests invoke real Rudy, not a bridge.
"""
import pathlib,subprocess,sys,unittest
ROOT=pathlib.Path(__file__).resolve().parents[2]
RUDY=ROOT/"build"/"Release"/"rudy.exe"
SAMPLES=[
 ("dict_append_mid","d={1:2,3:4};it=iter(d);print(next(it));d[5]=6\ntry:\n print(next(it))\nexcept RuntimeError:\n print('changed')"),
 ("dict_remove_mid","d={1:2,3:4};it=iter(d);print(next(it));del d[3]\ntry:\n print(next(it))\nexcept RuntimeError:\n print('changed')"),
 ("dict_append_before_first","d={1:2};it=iter(d);d[2]=3\ntry:\n print(next(it))\nexcept RuntimeError:\n print('changed')"),
 ("dict_replace_value","d={1:2,3:4};it=iter(d);d[1]=99;print(sorted(list(it)))"),
 ("dict_independent","d={1:2,3:4};i=iter(d);j=iter(d);print(next(i),next(j))"),
 ("set_append_mid","s={1,2};it=iter(s);print(next(it));s.add(3)\ntry:\n print(next(it))\nexcept RuntimeError:\n print('changed')"),
]
class DictSetMutationParity(unittest.TestCase):
    def test_native_vs_cpython(self):
        for name,src in SAMPLES:
            with self.subTest(case=name):
                cp=subprocess.run([sys.executable,"-c",src],capture_output=True,encoding="utf-8",errors="replace")
                rd=subprocess.run([str(RUDY),"--python","-c",src],capture_output=True,encoding="utf-8",errors="replace")
                self.assertEqual((cp.returncode,cp.stdout),(rd.returncode,rd.stdout),
                    f"{name}: cp={cp.stderr!r} rudy={rd.stderr!r}")
if __name__=="__main__":unittest.main()
