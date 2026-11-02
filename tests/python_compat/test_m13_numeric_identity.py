"""M13 numeric-object identity invariants and behavior parity.

The object-identity fix must not break operations, hashes, key lookup,
range/slice indexes, bool/int caching, and legacy Rudy semantics.
"""
import pathlib,subprocess,sys,unittest,os
RUDY=pathlib.Path(__file__).resolve().parents[2]/"build"/"Release"/"rudy.exe"
ORACLE=pathlib.Path(os.environ.get("RUDY_CPYTHON315_ORACLE",r"C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe"))
CASES=[
("identity_fresh", "a=int('999');b=int('999');c=a;print(a is b,a is c)"),
("identity_small_cache", "a=int('255');b=int('255');print(a is b)"),
("identity_small_limit", "a=int('256');b=int('256');print(a is b)"),
("identity_over_cache", "a=int('257');b=int('257');print(a is b)"),
("identity_neg_cache", "a=int('-5');b=int('-5');print(a is b)"),
("identity_1024_cache", "a=int('1024');b=int('1024');print(a is b)"),
("identity_1025_fresh", "a=int('1025');b=int('1025');print(a is b)"),
("identity_neg_over_cache", "a=int('-6');b=int('-6');print(a is b)"),
("identity_float_input", "a=int(999.0);b=int(999.0);print(a is b,a==b)"),
("numbers_add_sub_mul", "a=int('999');print(a+1,a-1,a-2,a*2,a+3)"),
("numbers_div_mod", "a=int('999');print(a//2,a%2,a/2)"),
("numbers_compare", "a=int('999');print(a==999,a>998,a<1000,a<=999,a>=999,a!=998)"),
("numbers_hash", "a=int('999');print(hash(a)==hash(999))"),
("numbers_dict_key", "d={int('999'):'yes'};print(d[999])"),
("numbers_set_membership", "s={int('999')};print(999 in s)"),
("numbers_list_index", "a=int('2');print([10,20,30][a])"),
("numbers_list_index_257", "a=int('257');print(list(range(260))[a])"),
("numbers_range", "print(list(range(int('258')))[-1])"),
("numbers_slice", "a=int('258');print(list(range(260))[a:a+2])"),
("numbers_str_repr_type", "a=int('999');print(str(a),repr(a),type(a).__name__)"),
("numbers_int_conversion", "a=int('999');b=int(a);print(a is b)"),
("numbers_large", "a=int('999999999999999999999999');b=int('999999999999999999999999');print(a==b,a is b,a+1)"),
("numbers_bool", "a=int('999');print(bool(a),bool(int('0')))"),
("numbers_float_mix", "a=int('999');print(a+1.5,a*1.5)"),
("numbers_bitwise", "a=int('999');print(a&7,a|1,a^2,a<<1,a>>1)"),
("numbers_abs_neg", "a=int('-999');print(abs(a),-a)"),
]
class NumericIdentityParity(unittest.TestCase):
 def test_cpython(self):
  if not ORACLE.is_file(): self.skipTest("Pinned CPython 3.15.2 oracle not available")
  for name,src in CASES:
   with self.subTest(case=name):
    cp=subprocess.run([str(ORACLE),"-c",src],capture_output=True,text=True,errors="replace")
    rd=subprocess.run([str(RUDY),"--python","-c",src],capture_output=True,text=True,errors="replace")
    self.assertEqual((cp.returncode,cp.stdout),(rd.returncode,rd.stdout),f"{name}\nCP:{cp.stderr}\nRD:{rd.stderr}")
if __name__=="__main__":unittest.main()
