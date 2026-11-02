"""Native lazy iterator parity for CPython and Rudy (no CPython bridge)."""
import pathlib
import subprocess
import sys
import unittest

ROOT=pathlib.Path(__file__).resolve().parents[2]
RUDY=ROOT/"build"/"Release"/"rudy.exe"
CASES=[
("list mutation","a=[1,2]; it=iter(a); print(next(it)); a.append(3); print(list(it))"),
("independent cursors","a=[1,2]; i=iter(a); j=iter(a); print(next(i),next(i),next(j))"),
("default exhaustion","i=iter([]); print(next(i, 'end'), next(i, 'done'))"),
("None yielded","i=iter([None,3]); print(next(i),next(i))"),
("Unicode iteration","print(list(iter('éß')))"),
("dictionary iteration","print(sorted(list(iter({2:'b',1:'a'}))))"),
("zip uneven","print(list(zip([1,2,3],[4])))"),
("zip empty","print(list(zip()), next(zip(), 'done'))"),
("zip side effect","a=[1,2]; z=zip(a,[3,4,5]); a.append(6); print(list(z))"),
("enumerate Unicode","print(list(enumerate('éß',10)))"),
("enumerate empty","print(list(enumerate([])), next(enumerate([]), 'done'))"),
("generator None","def g():\n    yield None\n    yield 2\nprint(list(zip(g(),[3,4])))"),
]
class LazyIteratorParity(unittest.TestCase):
    def test_native_behavior(self):
        for name,source in CASES:
            with self.subTest(name=name):
                cp=subprocess.run([sys.executable,"-c",source],capture_output=True,text=True,errors="replace")
                rd=subprocess.run([str(RUDY),"--python","-c",source],capture_output=True,text=True,errors="replace")
                self.assertEqual((cp.returncode,cp.stdout),(rd.returncode,rd.stdout),
                  f"case={name}, CPython stderr={cp.stderr!r}, Rudy stderr={rd.stderr!r}")

if __name__=="__main__":
    unittest.main()
