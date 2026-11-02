"""M4-A indentation diagnostics: compare real native Rudy CLI and CPython."""
import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUDY = ROOT / "build" / "Release" / "rudy.exe"

class IndentationErrorParity(unittest.TestCase):
    def test_expected_indentation(self):
        cases = [
            "def f():\nprint(1)",
            "if True:\nprint(1)",
            "class Demo:\npass",
            "def f():\n    print(1)\n     print(2)",
        ]
        for source in cases:
            with self.subTest(source=source):
                cp = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True, errors="replace")
                rd = subprocess.run([str(RUDY), "--python", "-c", source], capture_output=True, text=True, errors="replace")
                self.assertNotEqual(cp.returncode, 0)
                self.assertNotEqual(rd.returncode, 0)
                self.assertIn("IndentationError", cp.stderr)
                self.assertIn("IndentationError", rd.stderr)

if __name__ == "__main__":
    unittest.main()
