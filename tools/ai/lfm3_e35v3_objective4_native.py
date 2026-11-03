#!/usr/bin/env python3
"""Bounded parallel E35-v3 native Rudy objective-only probe.

Four prespecified cases: ID/EN calculation and Unicode. Dataset still synthetic,
not human gold, not a replacement for 100-record holdout or release gates.
"""
from __future__ import annotations
import argparse,concurrent.futures,hashlib,json,os,re,subprocess,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lfm3_e35v3_native_pilot import ROOT,DATA,MODELS,RESULT_RE,score_objective,sha
POLICY=ROOT/"docs/audits/e33f_quality/full-answer-policy-v1.json"
EXE=ROOT/"build/e33f_quality_runner_fresh/Release/rudy_e33f_quality_runner.exe"

def selected():
 rows=[json.loads(line) for line in DATA.read_text("utf-8").splitlines() if line.strip()]
 result=[r for r in rows if r["split"]=="holdout" and r["category"] in ("calculation","unicode") and r["id"].endswith("-01")]
 if len(result)!=4 or {(r["language"],r["category"]) for r in result}!={("id","calculation"),("id","unicode"),("en","calculation"),("en","unicode")}:
  raise ValueError("four fixed objective cases not available")
 return result

def one_case(quant,row,out_dir,model,policy):
 env=os.environ.copy()
 env["RUDY_LFM3_MATVEC_WORKERS"]="4"
 env["RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT"]="1" if quant=="Q6_K" else "0"
 env["RUDY_E33F_SYSTEM_TEXT"]=policy["system_text"]
 started=time.monotonic()
 proc=subprocess.run([str(EXE),str(model),"48"],cwd=ROOT,env=env,
    input=row["id"]+"\t"+row["prompt"]+"\nQUIT\n",
    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=600)
 log=out_dir/(row["id"]+".log")
 log.write_text(proc.stdout,"utf-8")
 lines=[RESULT_RE.fullmatch(s) for s in proc.stdout.splitlines()]
 lines=[s for s in lines if s]
 if (proc.returncode!=0 or len(lines)!=1 or lines[0][1]!=row["id"] or
     "EXIT_OK served=1 model_loads=1" not in proc.stdout):
  raise RuntimeError(f"native runner failed/incomplete {row['id']} (code={proc.returncode})")
 m=lines[0]
 text=bytes.fromhex(m[6]).decode("utf-8")
 score=score_objective(row,text)
 if score is None:raise ValueError("this runner requires objective ground truth")
 return {"case_id":row["id"],"category":row["category"],"language":row["language"],
        "objective_success":bool(score),"eos":m[4]=="1",
        "input_tokens":int(m[2]),"output_tokens":int(m[3]),
        "seconds":float(m[5]),"wall_seconds":round(time.monotonic()-started,3),
        "text":text,"log_sha256":sha(log)}

def run(quant,out_dir):
 rel,digest=MODELS[quant];model=ROOT/rel
 if sha(model)!=digest:raise ValueError("model SHA changed")
 if not EXE.is_file():raise ValueError("missing native Rudy quality runner")
 policy=json.loads(POLICY.read_text("utf-8"))
 if policy["status"]!="LOCKED_BEFORE_HOLDOUT_OUTPUT_REVIEW":raise ValueError("policy not locked")
 rows=selected()
 out=out_dir/quant;out.mkdir(parents=True,exist_ok=True)
 t=time.monotonic()
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  futures=[pool.submit(one_case,quant,r,out,model,policy) for r in rows]
  results=[f.result() for f in futures]  # any exception fails closed
 summary={"schema":"rudy.e35v3.objective4-native.v1","status":"COMPLETE_SCOPED_OBJECTIVE_PROBE",
          "quant":quant,"source_type":"synthetic","human_gold":False,
          "original_e33f_gate":"FAIL Q6/Q8 9/12; not touched",
          "source_dataset_sha256":sha(DATA),"policy_sha256":sha(POLICY),
          "native_executable_sha256":sha(EXE),"model_sha256":digest,
          "max_new_tokens":48,"expected_cases":4,"completed_cases":len(results),
          "objective_passed":sum(x["objective_success"] for x in results),
          "elapsed_wall_seconds":round(time.monotonic()-t,3),
          "cases":results,
          "limitations":[
            "Four selected synthetic objective tasks, 2 per language; 496 other v3 records not run.",
            "The 100-case v3 holdout and human blinded review remain open.",
            "This exact text matching is not independent human semantic adjudication.",
            "One process per case causes 4 model loads; process wall cannot be compared directly with persistent batching or 4-vCPU host TTFT."
          ]}
 (out/"report.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n","utf-8")
 print("E35_OBJECTIVE4_DONE",quant,summary["objective_passed"],"/4","seconds",summary["elapsed_wall_seconds"],flush=True)
if __name__=="__main__":
 ap=argparse.ArgumentParser()
 ap.add_argument("--quant",choices=MODELS,required=True)
 ap.add_argument("--out",type=Path,default=ROOT/"docs/audits/e35_quality_500/objective4_runs")
 args=ap.parse_args();run(args.quant,args.out)
