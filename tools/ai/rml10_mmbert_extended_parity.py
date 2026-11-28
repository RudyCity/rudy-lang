"""M1 extended parity: truncation, sequence pairs, decoder and batch padding."""
from __future__ import annotations
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[2]
TOKEN=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/tokenizer/tokenizer.json")
PIN="1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a"
EXE=ROOT/"build/rml10-mmbert/cargo/debug/rudy-mmbert-tokenize.exe"

def run(requests):
    p=subprocess.run([str(EXE),str(TOKEN),PIN],
            input="".join(json.dumps(v,ensure_ascii=False)+"\n" for v in requests),
            capture_output=True,text=True,encoding="utf-8",timeout=140)
    if p.returncode:
        raise RuntimeError(f"Native exited {p.returncode}: {p.stderr[-1500:]}")
    result=[json.loads(x) for x in p.stdout.splitlines()]
    if len(result)!=len(requests):raise AssertionError("WRONG_NATIVE_OUTPUT_COUNT")
    return result

def main():
    if hashlib.sha256(TOKEN.read_bytes()).hexdigest()!=PIN:
        raise ValueError("HASH_DRIFT")
    tok=Tokenizer.from_file(str(TOKEN))
    samples=[
        "", "a"*2000, "halo " *100, "你好世界"*100, "😃🍉"*200,
        "<bos> <eos> <mask>", "\t\n \r", "\u0301"*100,
        " " *200, "line\n"*300, "Αθήνα "*100, "абвгд "*120,
        "🐱\u200d👤"*80, "word\u00a0space"*80
    ]
    requests=[{"text":s} for s in samples]
    requests += [{"text":x,"pair":y} for x,y in [
         ("hello","world"),("",""),("hello world "*80,"你好 世界 "*60),
         ("🍉"*500,"python "*100),("abc "*100,"test "*100),
         ("  spaced  "," a  "),("<bos>", "<eos>"),("a"*400,"b"*400)]]
    expected=[tok.encode(v["text"],v.get("pair")).ids for v in requests]
    actual=run(requests)
    mismatches=[]
    for i,(a,e) in enumerate(zip(actual,expected)):
        if a["ids"]!=e:mismatches.append({"index":i,"kind":"encode","expected":e[:25],"got":a["ids"][:25],
                                             "elen":len(e),"glen":len(a["ids"])})
    # Batch semantics: Postprocessor + LongestFirst 96 max + right padding.
    batches=[
        ["hello","world  world"," 😀🌍 ", ""],
        ["a"*500,"  ","你好","abc "*100],
        ["<bos>","<pad>","x\t x",""],
    ]
    batch_req=[{"batch":b, "padding":True} for b in batches]
    native_batch=run(batch_req)
    for j,(batch,native) in enumerate(zip(batches,native_batch)):
        hf=tok.encode_batch(batch,add_special_tokens=True)
        want_ids=[a.ids for a in hf];want_mask=[a.attention_mask for a in hf]
        if native["ids"]!=want_ids or native["attention_mask"]!=want_mask:
            mismatches.append({"index":j,"kind":"batch","expected":want_ids[:2],"got":native["ids"][:2]})
    ids=[tok.encode(s).ids for s in samples[:10]]
    decode_requests=[{"decode":v, "skip_special_tokens":True} for v in ids]
    native_dec=run(decode_requests)
    for j,(ids_,actual) in enumerate(zip(ids,native_dec)):
        want=tok.decode(ids_,skip_special_tokens=True)
        if actual["text"]!=want:
            mismatches.append({"index":j,"kind":"decode","expected":want[:100],"got":actual["text"][:100]})
    result={"schema":"rudy.rml10.mmbert-extended-parity.v1",
            "single_or_pair_count":len(requests),
            "batch_cases":len(batches),
            "decode_cases":len(decode_requests),
            "mismatch_count":len(mismatches),"mismatch_samples":mismatches[:10],
            "release_go":False}
    out=ROOT/"build/rml10-mmbert/extended-parity.json"
    if out.exists(): raise FileExistsError(str(out))
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if not mismatches else 1

if __name__=="__main__":
    sys.exit(main())
