"""Independent broader native-vs-CPython adversarial smoke, not part of 239 baseline."""
import pathlib,subprocess,sys,json,argparse,os
ROOT=pathlib.Path(__file__).resolve().parents[2]
cli=argparse.ArgumentParser()
PINNED_CPYTHON=pathlib.Path(os.environ.get(
    "RUDY_CPYTHON315_ORACLE",
    r"C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe"
))
cli.add_argument("--cpython",default=str(PINNED_CPYTHON),
                 help="Pinned CPython 3.15.2 executable (required; never silently use host Python)")
cli.add_argument("--report",default=str(ROOT/"docs/audits/python-compat-expanded-smoke-20261102.json"))
opts=cli.parse_args()
oracle=pathlib.Path(opts.cpython)
if not oracle.is_file():
    cli.error(f"Pinned CPython 3.15.2 oracle not found: {oracle}")
version=subprocess.run([str(oracle),"-c","import sys;print(sys.version_info[:3])"],
                       capture_output=True,text=True,check=True).stdout.strip()
if not version.startswith("(3, 15, 2)"):
    cli.error(f"Expected pinned CPython 3.15.2, found {version} at {oracle}")
RUDY=ROOT/"build"/"Release"/"rudy.exe"
samples={
"iter_zip_partial_exhaustion":"a=iter([1,2]);z=zip(a,[3]);print(next(z));print(next(a,'done'))",
"iter_enumerate_partial":"x=iter([4,5]);e=enumerate(x,7);print(next(e));print(next(x))",
"iter_map_lazy_mutation":"a=[1,2];m=map(lambda x:x+1,a);a.append(3);print(list(m))",
"iter_filter_mutation":"a=[0,1];f=filter(None,a);a.append(2);print(list(f))",
"zip_strict_mismatch":"try:\n print(list(zip([1,2],[3],strict=True)))\nexcept ValueError:\n print('mismatch')",
"unicode_surrogate_escape":"print(repr('\\ud800'))",
"nested_closure_unbound":"def outer():\n def inner(): return x\n print(inner())\n x=3\ntry: outer()\nexcept NameError: print('caught')",
"numeric_identity_fresh":"a=int('999');b=int('999');print(a is b,a==b)",
"list_comprehension_shadow":"x=3;print([x for x in range(2)],x)",
"generator_send":"def f():\n x=yield 1\n yield x\nit=f();print(next(it),it.send(9))",
"dict_iteration_mutation":"d={1:2,3:4};it=iter(d);print(next(it));d[5]=6\ntry: print(next(it))\nexcept RuntimeError: print('changed')",
"mro_diamond":"class A:pass\nclass B(A):pass\nclass C(A):pass\nclass D(B,C):pass\nprint([c.__name__ for c in D.__mro__])",
"lambda_keyword_only":"f=lambda a,*,b=2:a+b\nprint(f(3))",
"fstring_debug":"a=7\nprint(f'{a=}')",
"match_guard":"x=3\nmatch x:\n case y if y>2: print(y)\n case _: print('none')",
"exception_group":"try:\n raise ExceptionGroup('x',[ValueError('v')])\nexcept* ValueError as e:\n print(type(e).__name__)",
}
out=[]
for name,code in samples.items():
    def run(exe):
        try:
            p=subprocess.run(exe+["-c",code],capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=5)
            return {"exit":p.returncode,"stdout":p.stdout,"stderr":p.stderr[-450:]}
        except subprocess.TimeoutExpired:
            return {"exit":"TIMEOUT","stdout":"","stderr":""}
    cp=run([opts.cpython])
    rd=run([str(RUDY),"--python"])
    ok=(cp["exit"]==rd["exit"] and cp["stdout"]==rd["stdout"])
    out.append({"case":name,"match":ok,"cpython":cp,"rudy":rd})
    print(("PASS " if ok else "FAIL "),name, "Rudy:", repr(rd["stdout"][:90]),rd["exit"])
p=pathlib.Path(opts.report)
p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("RESULT",sum(x["match"] for x in out),"/",len(out),"JSON",p)
