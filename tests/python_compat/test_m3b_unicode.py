"""Unicode M3-B strict Python mode parity (native Rudy, no bridge)."""
import pathlib
import subprocess
import sys
import unittest

ROOT=pathlib.Path(__file__).resolve().parents[2]
RUDY=ROOT/"build"/"Release"/"rudy.exe"

def compare(source, expect_error=False):
    a=subprocess.run([sys.executable,"-c",source],encoding="utf-8",errors="replace",capture_output=True)
    b=subprocess.run([str(RUDY),"--python","-c",source],encoding="utf-8",errors="replace",capture_output=True)
    if expect_error:
        assert a.returncode != 0, (source,a.stdout,a.stderr)
        assert b.returncode != 0, (source,b.stdout,b.stderr)
        assert "SyntaxError" in a.stderr and "SyntaxError" in b.stderr,(a.stderr,b.stderr)
    else:
        assert (a.returncode,a.stdout)==(b.returncode,b.stdout),(
           source,a.returncode,a.stdout,a.stderr,b.returncode,b.stdout,b.stderr
        )

class UnicodeBParity(unittest.TestCase):
    def test_unicode_identifiers(self):
        for source in ["résultat = 42\nprint(résultat)",
                       "变量 = 19\nprint(变量)",
                       "κόσμος = 5\nprint(κόσμος)",
                       "re\u0301sult = 11\nprint(re\u0301sult)"]:
            with self.subTest(source=source):compare(source)

    def test_unicode_identifier_negative(self):
        for source in ["📦 = 5", "２abc = 1"]:
            with self.subTest(source=source):compare(source,True)

    def test_unicode_escape_literals(self):
        for source in [r'print("\u0041\U0001F600")',
                       r'print("\u0041" "\U0001F600")',
                       r'print("\u00e9", "\u732b", "\U0001f40d")',
                       r'print(r"\u0041\U0001F600")']:
            with self.subTest(source=source):compare(source)

    def test_unicode_escape_invalid(self):
        for source in [r'print("\u12")',r'print("\uZZZZ")',r'print("\U00110000")']:
            with self.subTest(source=source):compare(source,True)

    def test_nfkc_identifiers(self):
        for source in [
            "K = 99\nprint(K)",
            "Å = 7\nprint(Å)",
            "ｘ = 8\nprint(x)",
            "def f(K): return K\nprint(f(19))",
            "def f():\n    K = 7\n    return K\nprint(f())",
            "K = 4\nK = 5\nprint(K, K)",
        ]:
            with self.subTest(source=source):compare(source)

    def test_unicode_casefold(self):
        for source in ['print("Straße".casefold())','print("İ".casefold())',
                       'print("ΣΣ".casefold())','print("ﬃ".casefold())',
                       'print("𐐀".casefold())']:
            with self.subTest(source=source):compare(source)

if __name__=="__main__":
    unittest.main()
