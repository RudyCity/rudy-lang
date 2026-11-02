"""M3-A: Windows CLI Unicode argv and UTF-8 codepoint semantics.

These tests compare native Rudy execution (no bridge) with CPython's behavior.
They exercise both -c arguments and .py files, not just the test manifest.
"""
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUDY = ROOT / "build" / "Release" / "rudy.exe"


class UnicodeCodepointParity(unittest.TestCase):
    def run_python(self, source, file_mode=False):
        if not file_mode:
            a = [sys.executable, "-c", source]
            b = [str(RUDY), "--python", "-c", source]
            cp = subprocess.run(a, capture_output=True, encoding="utf-8", errors="replace")
            rd = subprocess.run(b, capture_output=True, encoding="utf-8", errors="replace")
        else:
            with tempfile.TemporaryDirectory() as directory:
                path = pathlib.Path(directory) / "unicode_source.py"
                path.write_text(source, encoding="utf-8")
                cp = subprocess.run([sys.executable, str(path)], capture_output=True, encoding="utf-8", errors="replace")
                rd = subprocess.run([str(RUDY), str(path)], capture_output=True, encoding="utf-8", errors="replace")
        self.assertEqual((rd.returncode, rd.stdout), (cp.returncode, cp.stdout),
                         f"source={source!r}\nCPython={cp.stderr!r}\nRudy={rd.stderr!r}")

    def test_cafe(self):
        self.run_python("print(len('café'), 'café'[3], 'café'[::-1])")

    def test_emoji(self):
        self.run_python("print(len('🐍✨'), '🐍✨'[0], '🐍✨'[-1])")

    def test_cjk(self):
        self.run_python("print(len('猫狗'), '猫狗'[1])")

    def test_combining_characters(self):
        self.run_python("print(len('e\u0301'), 'e\u0301'[0], 'e\u0301'[1])")

    def test_forward_slice(self):
        self.run_python("print('a🐍b✨c'[1:4])")

    def test_reverse_slice(self):
        self.run_python("print('a🐍b✨c'[::-1])")

    def test_negative_stride(self):
        self.run_python("print('a🐍b✨c'[-1:0:-2])")

    def test_clamped_indices(self):
        self.run_python("print('é🐍'[-999:999], 'é🐍'[99:])")

    def test_default_negative_stop(self):
        self.run_python("print('🐍é'[-1::-1])")

    def test_empty(self):
        self.run_python("print(len(''), ''[::-1], ''[::5])")

    def test_large_stride(self):
        self.run_python("print('a🐍c'[::1000000])")

    def test_file_input_utf8(self):
        self.run_python("s = 'café🐍✨'\nprint(len(s), s[3], s[-2], s[::-1])\n", file_mode=True)

    def test_ascii_regression(self):
        self.run_python("print('abcdef'[1:6:2], 'abcdef'[::-2], len('abcdef'))")


if __name__ == "__main__":
    unittest.main()
