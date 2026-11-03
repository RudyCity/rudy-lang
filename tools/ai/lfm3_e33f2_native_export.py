#!/usr/bin/env python3
"""First-party native F32-logit export with provenance and strict prompt replay."""
from __future__ import annotations
import argparse,hashlib,json,os,subprocess,re,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
ORACLE=ROOT/"docs/audits/2026-11-02-rudy-r8e30-12case-official-bf16-first-token.json"
CASES=("id_refund","id_cancel","en_shipping","en_payment","id_stock","en_stock")
MODELS={
 "Q6_K":("build/lfm3_r8e12_official/LFM3-1.7B-Q6_K.gguf","54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"),
 "Q8_0":("build/lfm3_r8e12_official/LFM3-1.7B-Q8_0.gguf","8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6"),
}
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--quant",choices=MODELS,required=True)
    ap.add_argument("--exe",type=Path,default=ROOT/"build/e33f_full_vocab_runner/Release/rudy_e33f_full_vocab_runner.exe")
    ap.add_argument("--output-dir",type=Path,default=ROOT/"build/e33f_full_vocab_evidence")
    ap.add_argument("--cases",nargs="+",default=list(CASES))
    ap.add_argument("--timeout",type=int,default=1800)
    ap.add_argument("--dump-norm",action="store_true",help="E33-F3 isolated native final-norm export")
    args=ap.parse_args()
    mrel,digest=MODELS[args.quant];model=ROOT/mrel
    if sha(model)!=digest:ap.error("pinned GGUF checksum mismatch")
    exe=args.exe.resolve()
    if not exe.is_file():ap.error("native full-vocab runner missing")
    oracle=json.loads(ORACLE.read_text("utf-8"))
    cases={c["id"]:c for c in oracle["cases"]}
    if len(set(args.cases))!=len(args.cases) or any(i not in CASES or i not in cases for i in args.cases):
        ap.error("unexpected/repeated case")
    out=(args.output_dir/args.quant).resolve()
    if not out.is_relative_to((ROOT/"build").resolve()):ap.error("research output must stay in build/")
    out.mkdir(parents=True,exist_ok=True)
    payload="".join(i+"\t"+",".join(map(str,cases[i]["official_prompt_token_ids"]))+"\n" for i in args.cases)+"QUIT\n"
    env=os.environ.copy();env["RUDY_LFM3_MATVEC_WORKERS"]="4";env["RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT"]="1" if args.quant=="Q6_K" else "0"
    env["RUDY_E33F3_DUMP_NORM"]="1" if args.dump_norm else "0"
    t=time.monotonic()
    p=subprocess.run([str(exe),str(model),str(out)],input=payload,cwd=ROOT,env=env,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=args.timeout,check=False)
    (out/"run.log").write_text(p.stdout,"utf-8")
    results={}
    for line in p.stdout.splitlines():
        if line.startswith("RESULT\t"):
            cols=line.split("\t");cid=cols[1]
            if cid in results: raise RuntimeError("duplicate native result")
            results[cid]={"top1":int(re.search(r"top1=(\d+)",line).group(1)),
                          "tokens":int(re.search(r"tokens=(\d+)",line).group(1))}
    complete=p.returncode==0 and "EXIT_OK\tserved="+str(len(args.cases)) in p.stdout and set(results)==set(args.cases)
    rows=[]
    for cid in args.cases:
        path=out/f"{cid}.f32"
        if not path.exists() or path.stat().st_size!=128000*4 or cid not in results:complete=False;continue
        row={"case_id":cid,"prompt_token_ids":cases[cid]["official_prompt_token_ids"],
             "top1":results[cid]["top1"],"native_file":str(path.relative_to(ROOT)),
             "sha256":sha(path),"vocab_size":128000,"tokens":results[cid]["tokens"]}
        if args.dump_norm:
            norm=out/f"{cid}.norm.f32"
            if not norm.is_file() or norm.stat().st_size!=2048*4:complete=False;continue
            row["norm_file"]=str(norm.relative_to(ROOT));row["norm_sha256"]=sha(norm)
        rows.append(row)
    result={"schema":"rudy.e33f2.native-full-vocab.v1","status":"COMPLETE" if complete else "FAIL_INCOMPLETE",
            "quant":args.quant,"model_sha256":digest,"runner_sha256":sha(exe),"elapsed_seconds":round(time.monotonic()-t,2),
            "dump_norm":args.dump_norm,"exit_code":p.returncode,"expected":len(args.cases),"observed":len(rows),"cases":rows}
    (out/"manifest.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n","utf-8")
    print("NATIVE_LOGITS",result["status"],args.quant,len(rows),"/",len(args.cases),flush=True)
    if not complete:raise SystemExit(1)

if __name__=="__main__":main()
