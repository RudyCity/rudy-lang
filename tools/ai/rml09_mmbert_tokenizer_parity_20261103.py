"""RML09 strict mmBERT native-tokenizer development contract.

Verifies ALL 432 AI Silver TRAIN examples against the pinned official
HF tokenizer.json using the standalone Rust tokenizers engine, rather
than trusting the original Transformers-wrapper tokenization.
This does NOT claim Rust/Python tokenizers is already embedded in Rudy.

Important Gemma2/mmBERT requirements:
- BPE 256k family, byte_fallback, official 34MB serialized asset
- Metaspace '▁' split and space->metaspace normalization
- single-sequence BOS=2, EOS=1, PAD=0
- every actual TRAIN source case must match *exact ID sequence*, not
  merely length or encoding shape.

No model training, no DEV/TEST or human gold leakage, no downloads.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from rudy_mmbert_checkpoint_contract import checksum
from rml05_q15_token_train_bridge import read

ROOT=Path(__file__).resolve().parents[2]
CIKA=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd")
TOKENIZER=CIKA/"build/q15a-mmbert-headonly-reflex-guardian-v5/tokenizer/tokenizer.json"
CORPUS=ROOT/"build/rudy_mmbert_lora/rml05_q15_train_tokens.local.jsonl"
PIN="1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a"

def verify(*,tokenizer=TOKENIZER,corpus=CORPUS,cika=CIKA):
    tokenizer=Path(tokenizer);corpus=Path(corpus);cika=Path(cika)
    actual=checksum(tokenizer)
    if actual!=PIN:raise ValueError("RML09_MM_BERT_TOKENIZER_HASH_DRIFT")
    cfg=json.loads(tokenizer.read_text(encoding="utf-8"))
    vocab=cfg["model"]["vocab"]
    architecture={
       "model_type":cfg["model"]["type"],
       "pretokenizer_type":cfg["pre_tokenizer"]["type"],
       "pretokenizer_replacement":cfg["pre_tokenizer"]["replacement"],
       "pretokenizer_split":cfg["pre_tokenizer"]["split"],
       "normalizer_type":cfg["normalizer"]["type"],
       "normalizer_space_replacement":cfg["normalizer"]["content"],
       "bos_id":vocab["<bos>"],
       "eos_id":vocab["<eos>"],
       "pad_id":vocab["<pad>"],
       "byte_fallback":cfg["model"]["byte_fallback"],
    }
    expected={
       "model_type":"BPE",
       "pretokenizer_type":"Metaspace",
       "pretokenizer_replacement":"▁",
       "pretokenizer_split":True,
       "normalizer_type":"Replace",
       "normalizer_space_replacement":"▁",
       "bos_id":2,"eos_id":1,"pad_id":0,
       "byte_fallback":True,
    }
    if architecture!=expected:raise ValueError("RML09_MM_BERT_TOKENIZER_ARCH_CHANGED")
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(tokenizer))
    sys.path.insert(0,str(cika))
    from q15aa_train_silver import read as load_aa
    from q15x_preregistered_source import load_verified
    aa,_=load_aa()
    xx,_=load_verified()
    xx=[row for row in xx if row["split"]=="train"]
    original={row["id"]:row for row in xx+aa}
    rows,manifest=read(corpus)
    if len(original)!=432 or len(rows)!=432 or set(original)!={r["id"] for r in rows}:
        raise ValueError("RML09_TRAIN_ONLY_JOIN_FAILED")
    cases=[]
    for row in rows:
        original_row=original[row["id"]]
        if original_row["split"]!="train" or row["split"]!="train":
            raise ValueError("RML09_CONSUMED_TEST_CONTAMINATION")
        ids=tok.encode(original_row["text"],add_special_tokens=True).ids
        if ids!=row["token_ids"]:
            raise ValueError("RML09_BPE_ID_PARITY_FAILED:"+row["id"])
        if ids[0]!=2 or ids[-1]!=1:
            raise ValueError("RML09_BOS_EOS_MISMATCH")
        cases.append((row["language"],row["kind"],len(ids)))
    if len(cases)!=432:raise ValueError("RML09_WRONG_TRAIN_COUNT")
    return {
       "schema":"rudy.rml09.mmbert-official-tokenizer-id-parity.v1",
       "tokenizer_sha256":actual,
       "tokenizer_json_bytes":tokenizer.stat().st_size,
       "architecture":architecture,
       "train_source_sha256":manifest["corpus_sha256"],
       "cases_compared":len(cases),
       "token_id_sequences_exact_matches":len(cases),
       "token_id_mismatches":0,
       "languages":dict(Counter(lang for lang,_,_ in cases)),
       "source_contexts":dict(Counter(context for _,context,_ in cases)),
       "minimum_tokens":min(n for _,_,n in cases),
       "maximum_tokens":max(n for _,_,n in cases),
       "reference_engine":"offline Rust Hugging Face Tokenizers, accessed through Python",
       "rudy_native_tokenizer_implemented":False,
       "production_approved":False,
       "release_decision":"NO_GO",
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    out=Path(args.out)
    if out.exists():raise FileExistsError("RML09_TOKENIZER_ORACLE_IMMUTABLE")
    report=verify()
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
