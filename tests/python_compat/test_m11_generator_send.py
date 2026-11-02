"""M11 native generator.send and next() resume semantics vs CPython."""
from pathlib import Path
import subprocess,sys,unittest
RUDY=Path(__file__).resolve().parents[2]/"build"/"Release"/"rudy.exe"
CASES=[
("send_after_next","def f():\n x=yield 1\n yield x\nit=f();print(next(it),it.send(9))"),
("send_none_next","def f():\n x=yield 1\n yield x\nit=f();print(next(it),next(it))"),
("send_initial_none","def f():\n x=yield 1\n yield x\nit=f();print(it.send(None),it.send(8))"),
("send_initial_non_none","def f():\n yield 1\nit=f()\ntry:\n it.send(2)\nexcept TypeError:\n print('caught')"),
("send_stop_iteration","def f():\n yield 1\nit=f();print(next(it))\ntry:\n it.send(None)\nexcept StopIteration:\n print('finished')"),
("send_yield_twice","def f():\n x=yield 1\n y=yield x+2\n yield y*3\nit=f();print(next(it),it.send(5),it.send(7))"),
("generator_existing_list","def f():\n yield 1\n yield None\n yield 3\nprint(list(f()))"),
]
class GeneratorSendParity(unittest.TestCase):
 def test_cpython(self):
  for name,source in CASES:
   with self.subTest(case=name):
    cp=subprocess.run([sys.executable,"-c",source],capture_output=True,encoding="utf-8",errors="replace")
    rd=subprocess.run([str(RUDY),"--python","-c",source],capture_output=True,encoding="utf-8",errors="replace")
    self.assertEqual((cp.returncode,cp.stdout),(rd.returncode,rd.stdout),f"{name}: CP={cp.stderr!r} Rudy={rd.stderr!r}")
if __name__=="__main__":unittest.main()
