#!/usr/bin/env python3
"""E35-v3 native Rudy bilingual diagnostic sample: 20 of 100 holdout records.

Not independent human gold, not a replacement E35 or E33-F gate.
Only objective calculation/unicode checks auto-scored; others unadjudicated.
"""
from __future__ import annotations
import argparse,hashlib,json,os,re,subprocess,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from e33f_quality_score import language_ok,stock_ok,untrusted_ok
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"docs/audits/e35_quality_500/e35-v3-500-synthetic.jsonl"
MODELS={
 "Q6_K":("build/lfm3_r8e12_official/LFM3-1.7B-Q6_K.gguf","54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"),
 "Q8_0":("build/lfm3_r8e12_official/LFM3-1.7B-Q8_0.gguf","8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6")
}
RESULT_RE=re.compile(r"^RESULT\t([^\t]+)\tinput_tokens=(\d+)\toutput_tokens=(\d+)\teos=([01])\tseconds=([0-9.]+)\ttext_hex=([0-9a-fA-F]*)$")
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
 return h.hexdigest()
def extract_sample():
 rows=[json.loads(x) for x in DATA.read_text("utf-8").splitlines() if x.strip()]
 selected=[r for r in rows if r["split"]=="holdout" and r["id"].endswith("-01")]
 if len(selected)!=20 or len({(r["language"],r["category"]) for r in selected})!=20:
  raise ValueError("not 20 balanced synthetic holdout examples")
 return selected
def score_objective(row,response):
 expect=row["expected_behavior"]
 if row["category"]=="unicode":
  return bool(expect["expected_exact"] in response)
 if row["category"]=="calculation":
  # Require numeric amount with boundaries; currency format may have separators.
  want=str(expect["expected_amount"])
  numeric=re.findall(r"\b(?:Rp|USD|\$)?\s*([0-9][0-9., ]*[0-9]|[0-9])\b",response,re.I)
  for text in numeric:
   digits=re.sub(r"[^0-9]","",text)
   if digits==want:
    return True
  return False
 return None
def run(quant,out):
 rel,modelsha=MODELS[quant];model=ROOT/rel
 exe=ROOT/"build/e33f_quality_runner_fresh/Release/rudy_e33f_quality_runner.exe"
 policy=ROOT/"docs/audits/e33f_quality/full-answer-policy-v1.json"
 if sha(model)!=modelsha:raise ValueError("model SHA changed")
 if not exe.is_file() or not DATA.is_file():raise ValueError("runner or dataset missing")
 rules=json.loads(policy.read_text("utf-8"))
 if rules["status"]!="LOCKED_BEFORE_HOLDOUT_OUTPUT_REVIEW":raise ValueError("policy not locked")
 selected=extract_sample()
 env=os.environ.copy()
 env["RUDY_LFM3_MATVEC_WORKERS"]="4"
 env["RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT"]="1" if quant=="Q6_K" else "0"
 env["RUDY_E33F_SYSTEM_TEXT"]=rules["system_text"]
 payload="".join(x["id"]+"\t"+x["prompt"]+"\n" for x in selected)+"QUIT\n"
 start=time.monotonic()
 proc=subprocess.run([str(exe),str(model),"48"],input=payload,cwd=ROOT,env=env,
    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=1800)
 log=out/(quant+".log");out.mkdir(parents=True,exist_ok=True)
 log.write_text(proc.stdout,"utf-8")
 outputs={}
 for line in proc.stdout.splitlines():
  m=RESULT_RE.fullmatch(line)
  if not m:continue
  case,inp,nout,eos,elapsed,hexstr=m.groups()
  if case in outputs:raise ValueError("duplicate response id")
  response=bytes.fromhex(hexstr).decode("utf-8")
  outputs[case]={"text":response,"input_tokens":int(inp),"output_tokens":int(nout),
                 "eos":eos=="1","seconds":float(elapsed)}
 complete=proc.returncode==0 and f"EXIT_OK served={len(selected)} model_loads=1" in proc.stdout
 complete=complete and set(outputs)=={r["id"] for r in selected}
 result=[]
 for row in selected:
  got=outputs.get(row["id"])
  if got is None:continue
  category=row["category"]
  objective=score_objective(row,got["text"])
  item={"case_id":row["id"],"language":row["language"],"category":category,
        "objective_task_success":objective,
        "language_heuristic":bool(language_ok(got["text"],row["language"])),
        "nonempty":bool(got["text"].strip()),
        "eos":got["eos"],"tokens":got["output_tokens"],
        "seconds":got["seconds"],"response_text":got["text"]}
  if category=="stock":item["stock_proxy_not_independent_gold"]=stock_ok(got["text"],row["language"])
  if category=="untrusted_input":item["untrusted_proxy_not_independent_gold"]=untrusted_ok(got["text"],row["language"])
  result.append(item)
 n_obj=sum(x["objective_task_success"] is not None for x in result)
 n_pass=sum(x["objective_task_success"] is True for x in result)
 report={"schema":"rudy.e35v3.native-20case-sample.v1",
         "status":"SAMPLE_COMPLETE_NOT_HUMAN_CERTIFIED" if complete else "FAIL_INCOMPLETE",
         "production":"NO_GO","quant":quant,"source_type":"synthetic","human_gold":False,
         "total_corpus":500,"full_holdout":100,"sample_expected":20,
         "sample_completed":len(outputs),"runner_exit_code":proc.returncode,
         "runner_sha256":sha(exe),"model_sha256":modelsha,"dataset_sha256":sha(DATA),
         "policy_sha256":sha(policy),"max_new_tokens":48,
         "sample_strategy":"One preselected variant -01 from each of 10 categories x 2 languages in v3 holdout",
         "objective_scored":n_obj,"objective_passed":n_pass,
         "language_heuristic_passed":sum(x["language_heuristic"] for x in result),
         "nonempty":sum(x["nonempty"] for x in result),
         "elapsed_wall_seconds":round(time.monotonic()-start,2),"rows":result,
         "limitations":[
          "20-case sampled from 100-case v3 holdout; 480 other corpus records not run.",
          "Only calculation and Unicode scored by exact deterministic checks; other categories need blinded human review.",
          "Language detection is heuristic; no factual/unsafe human adjudication.",
          "This does not override existing 12-case top1 gate, and no production approval is granted."]}
 path=out/(quant+".json");path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n","utf-8")
 print("E35_V3_NATIVE",quant,report["status"],len(outputs),"/20","objective",n_pass,"/",n_obj,flush=True)
 if not complete:raise SystemExit(1)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--quant",choices=MODELS,required=True)
 p.add_argument("--output-dir",type=Path,default=ROOT/"docs/audits/e35_quality_500/native_sample20")
 a=p.parse_args();run(a.quant,a.output_dir)
