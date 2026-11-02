"""M7-A catchable AttributeError parity across native receiver types."""
import pathlib
import subprocess
import sys
import unittest

ROOT=pathlib.Path(__file__).resolve().parents[2]
RUDY=ROOT/"build"/"Release"/"rudy.exe"

class AttributeErrorParity(unittest.TestCase):
    def test_missing_attribute_caught(self):
        samples=[
          ("integer","try:\n    (1).non_existent\nexcept AttributeError:\n    print('caught_int')"),
          ("string","try:\n    'hello'.non_existent\nexcept AttributeError:\n    print('caught_str')"),
          ("list","try:\n    [].non_existent\nexcept AttributeError:\n    print('caught_list')"),
          ("instance","class A:\n    pass\ntry:\n    A().non_existent\nexcept AttributeError:\n    print('caught_instance')")
        ]
        for name,source in samples:
            with self.subTest(name=name):
                cp=subprocess.run([sys.executable,"-c",source],capture_output=True,encoding="utf-8",errors="replace")
                rudy=subprocess.run([str(RUDY),"--python","-c",source],capture_output=True,encoding="utf-8",errors="replace")
                self.assertEqual((cp.returncode,cp.stdout),(rudy.returncode,rudy.stdout),
                                 f"{name}: CPython={cp.stderr!r}, Rudy={rudy.stderr!r}")

if __name__=="__main__":
    unittest.main()
