"""Differential test: Rudy native Rust mmBERT BPE vs pinned official HF Rust tokenizer.

Python and HF tokenizers are oracle ONLY, never invoked inside Rudy native runtime.
432 original TRAIN labels are joined from independent sources, plus 240 new
deterministic strings intentionally not sourced from Q15 DEV/TEST.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
TOOL=ROOT/"src/ai/native/mmbert_tokenizer"
CIKA=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd")
TOKENIZER=CIKA/"build/q15a-mmbert-headonly-reflex-guardian-v5/tokenizer/tokenizer.json"
PIN="1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a"
CORPUS=ROOT/"build/rudy_mmbert_lora/rml05_q15_train_tokens.local.jsonl"

def training_rows():
    sys.path.insert(0,str(ROOT/"tools/ai"))
    from rml05_q15_token_train_bridge import read
    rows,manifest=read(CORPUS)
    sys.path.insert(0,str(CIKA))
    from q15aa_train_silver import read as load_aa
    from q15x_preregistered_source import load_verified
    aa,_=load_aa()
    xx,_=load_verified()
    source={r["id"]:r for r in xx+aa if r["split"]=="train"}
    if len(source)!=432 or len(rows)!=432 or set(source)!={r["id"] for r in rows}:
        raise ValueError("RML10_TRAIN_JOIN_FAILED")
    return [(r["id"],source[r["id"]]["text"],r["token_ids"]) for r in rows]

def fresh_rows():
    # Distinct from Q15 DEV/TEST: all are synthetic new tests with a systematic
    # prefix instead of sampling any external experimental dataset.
    left=["Halo","Hello","こんにちは","안녕하세요","مرحبا","你好","😀","é","e\u0301",
          " \t","a   ","\n\n","C++","<bos>","<mask>","<unused0>"]
    right=["dunia","world","测试","混合 ID/EN","🤖","\r\n","dua  spasi","0xFA","XYZ_123",
           "🍉","\u200d","\u00a0","line\nnext","text <eos>","\u20ac","\u0009"]
    return [(f"fresh-{i:03d}",f"{left[i%len(left)]} {right[(i*7)%len(right)]} ::: {i}!",None)
            for i in range(240)]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--exe",type=Path,default=ROOT/"build/rml10-mmbert/cargo/debug/rudy-mmbert-tokenize.exe")
    ap.add_argument("--out",type=Path,default=ROOT/"build/rml10-mmbert/tokenizer-differential.json")
    args=ap.parse_args()
    from tokenizers import Tokenizer
    from rudy_mmbert_checkpoint_contract import checksum
    if checksum(TOKENIZER)!=PIN: raise ValueError("RML10_TOKENIZER_PIN_DRIFT")
    start=time.monotonic()
    cases=training_rows()+fresh_rows()
    source_ids={r[0] for r in cases}
    if len(cases)!=672 or len(source_ids)!=672:raise ValueError("RML10_CASE_COUNT")
    lines="".join(json.dumps({"text":text},ensure_ascii=False)+"\n" for _,text,_ in cases)
    run=subprocess.run([str(args.exe),str(TOKENIZER),PIN],
            input=lines,encoding="utf-8",errors="replace",capture_output=True,timeout=180)
    if run.returncode:
        raise RuntimeError(f"RML10_NATIVE_EXIT_{run.returncode}:{run.stderr[-2000:]}")
    raw=run.stdout.splitlines()
    if len(raw)!=len(cases):raise ValueError(f"RML10_OUTPUT_COUNT:{len(raw)}")
    oracle=Tokenizer.from_file(str(TOKENIZER))
    mismatches=[]
    for (name,text,pinned),line in zip(cases,raw):
        got=json.loads(line)["ids"]
        expected=oracle.encode(text,add_special_tokens=True).ids
        if pinned is not None and expected!=pinned:
            raise ValueError("RML10_OFFICIAL_TRAIN_JOIN_DRIFT:"+name)
        if got!=expected:
            mismatches.append({"id":name,"text":text[:80],"expected":expected[:50],"got":got[:50]})
    result={
      "schema":"rudy.rml10.native-mmbert-differential.v1",
      "total_cases":len(cases),
      "train_cases":432,
      "fresh_cases":240,
      "native_vs_hf_mismatches":len(mismatches),
      "example_mismatches":mismatches[:12],
      "elapsed_seconds":round(time.monotonic()-start,3),
      "engine":"Rudy native Rust metaspace BPE (HF Python oracle in verifier only)",
      "production_go":False,
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists():raise FileExistsError("RML10_IMMUTABLE_OUTPUT_EXISTS")
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if not mismatches else 1
if __name__=="__main__":
    sys.exit(main())
