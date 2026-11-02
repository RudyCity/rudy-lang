"""Independent PEP 654 adversarial differential probes (not release PASS gate).
Records both matching behavior and known gaps without hiding failures.
"""
from pathlib import Path
import os,subprocess,json
ROOT=Path(__file__).resolve().parents[2]
CP=Path(os.environ.get("RUDY_CPYTHON315_ORACLE",r"C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe"))
RD=ROOT/"build"/"Release"/"rudy.exe"
cases={
"except_star_raise_continues":"try:\n try:\n  raise ExceptionGroup('x',[ValueError('v'),TypeError('t')])\n except* ValueError as e:\n  print('value')\n  raise RuntimeError('r')\n except* TypeError as e:\n  print('type')\nexcept BaseException as e:\n print('outer',type(e).__name__)",
"subgroup_predicate":"e=ExceptionGroup('x',[ValueError('v'),TypeError('t')]);print(len(e.subgroup(lambda x:isinstance(x,ValueError)).exceptions))",
"group_split_nested":"e=ExceptionGroup('x',[ExceptionGroup('inner',[ValueError('v'),TypeError('t')])]);a,b=e.split(ValueError);print(len(a.exceptions[0].exceptions),len(b.exceptions[0].exceptions))",
"except_star_finally":"try:\n try:\n  raise ExceptionGroup('x',[ValueError('v'),TypeError('t')])\n except* ValueError:\n  print('value')\n finally:\n  print('finally')\nexcept ExceptionGroup as e:\n print('remaining',len(e.exceptions))",
"except_star_raise_basic":"try:\n try:\n  raise ExceptionGroup('x',[ValueError('v')])\n except* ValueError:\n  print('inside')\n  raise RuntimeError('r')\nexcept RuntimeError:\n print('raised')",
}
rows=[]
for name,src in cases.items():
 def run(exe,strict=False):
  cmd=[str(exe)]+(["--python"] if strict else [])+["-c",src]
  try:
   p=subprocess.run(cmd,capture_output=True,text=True,errors="replace",timeout=10)
   return {"exit":p.returncode,"stdout":p.stdout,"stderr_excerpt":p.stderr[:300]}
  except subprocess.TimeoutExpired:
   return {"exit":"TIMEOUT","stdout":"","stderr_excerpt":""}
 cp=run(CP);rd=run(RD,True)
 ok=(cp["exit"]==rd["exit"] and cp["stdout"]==rd["stdout"])
 rows.append({"case":name,"match":ok,"cpython315":cp,"rudy":rd})
 print(("PASS " if ok else "FAIL ")+name,repr(cp["stdout"]),repr(rd["stdout"]))
out=ROOT/"docs/audits/python-compat-m15-pep654-independent-challenge.json"
out.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("RESULT:",sum(x["match"] for x in rows),"/",len(rows),out)
