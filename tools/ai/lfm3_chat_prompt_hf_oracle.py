#!/usr/bin/env python3
"""LFM3 GGUF chat prompt test oracle, backed by official cached HF tokenizer.json.

The native encoder is not used. Inputs are serialized using the documented
structural subset of the actual GGUF Jinja template, then independently
tokenized by HuggingFace tokenizers.Tokenizer.
"""
import hashlib
import json
from pathlib import Path
from tokenizers import Tokenizer

TOKENIZER_JSON = (
    Path.home()/".cache"/"huggingface"/"hub"/"models--LiquidAI--LFM3-1.7B"/"snapshots"
    /"ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7"/"tokenizer.json"
)
OUT = Path("docs/audits/2026-11-02-rudy-r8e3-chat-hf-prompt-oracle.json")
INC = Path("tests/fixtures/lfm3_chat_hf_prompt_vectors.inc")
CASES = [
    ("user_hi_no_think", None, "Hi", False),
    ("system_halo_think", "You are helpful.", "Halo!", True),
    ("math_id_no_think", None, "Berapa hasil 12 dikali 7?", False),
]
def encode_prompt(system, user, thinking):
    s = "<|startoftext|>"
    if system:
        s += "<|im_start|>system\n"+system+"<|im_end|>\n"
    s += "<|im_start|>user\n"+user+"<|im_end|>\n"
    s += "<|im_start|>assistant\n"
    s += "<think>" if thinking else "<think></think>"
    return s

def main():
    if not TOKENIZER_JSON.is_file():
        raise SystemExit(f"Missing official HF tokenizer: {TOKENIZER_JSON}")
    tok = Tokenizer.from_file(str(TOKENIZER_JSON))
    rows=[]
    cpp=["/* Genuine independent official-HF tokenizer.json chat-format oracle. */",
         "#ifndef LFM3_CHAT_HF_PROMPT_VECTORS_INC",
         "#define LFM3_CHAT_HF_PROMPT_VECTORS_INC"]
    for name,system,user,thinking in CASES:
        text=encode_prompt(system,user,thinking)
        ids=tok.encode(text,add_special_tokens=False).ids
        cpp.append(f"static const int32_t k_chat_hf_{name}[] = {{")
        cpp.append("   "+", ".join(str(i) for i in ids)+",")
        cpp.append("};")
        rows.append({"name":name,"system":system,"user":user,
                     "enable_thinking":thinking,"prompt_text":text,
                     "token_ids":ids})
        print(name,len(ids),ids)
    cpp.append("#endif")
    INC.parent.mkdir(parents=True,exist_ok=True)
    INC.write_text("\n".join(cpp)+"\n",encoding="utf-8")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps({"official_tokenizer":str(TOKENIZER_JSON),
             "sha256":hashlib.sha256(TOKENIZER_JSON.read_bytes()).hexdigest(),
             "source":"HuggingFace tokenizers.Tokenizer.from_file",
             "cases":rows},indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
