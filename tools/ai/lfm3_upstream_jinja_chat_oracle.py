#!/usr/bin/env python3
"""R8-E7 upstream-source Jinja2 chat prompt/token-ID oracle.

This differs from the earlier hand-reconstructed chat oracle: it compiles the
ACTUAL locally cached LiquidAI chat_template.jinja with the HuggingFace
chat_template_utils compiler (generation block supported), and passes the
rendered string through official cached tokenizer.json.

No PyTorch model weights, network, downloads or Rudy native tokenizer calls.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

HF=Path.home()/".cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7"
OUT=Path("docs/audits/2026-11-02-rudy-r8e7-upstream-jinja-chat-oracle.json")
INC=Path("tests/fixtures/lfm3_upstream_jinja_chat_reference.inc")
CASES=[
    ("hi",None,"Hi",False),
    ("system_halo","You are helpful.","Halo!",True),
    ("math_id",None,"Berapa hasil 12 dikali 7?",False),
    ("utf8_system","Jawab singkat, gunakan bahasa Indonesia.","Apa kabar? 😊",False),
    ("multiline","Keep answers concise.","Line one.\nLine two.",True),
    ("empty_system","", "Testing 123",False),
]

def main():
    template_bytes=(HF/"chat_template.jinja").read_bytes()
    tokenizer_bytes=(HF/"tokenizer.json").read_bytes()
    render=_compile_jinja_template(template_bytes.decode("utf-8"))
    tok=Tokenizer.from_file(str(HF/"tokenizer.json"))
    records=[]
    lines=[
        "/* R8-E7 independent ACTUAL upstream LiquidAI Jinja2+HF tokenizer reference. */",
        "#ifndef LFM3_UPSTREAM_JINJA_CHAT_REFERENCE_INC",
        "#define LFM3_UPSTREAM_JINJA_CHAT_REFERENCE_INC",
    ]
    for name,sys,user,think in CASES:
        messages=[]
        if sys: messages.append({"role":"system","content":sys})
        messages.append({"role":"user","content":user})
        rendered=render.render(
            messages=messages,tools=None,add_generation_prompt=True,
            enable_thinking=think,preserve_thinking=False,
            bos_token="<|startoftext|>",eos_token="<|im_end|>",
            raise_exception=lambda msg: (_ for _ in ()).throw(ValueError(msg)),
        )
        ids=tok.encode(rendered,add_special_tokens=False).ids
        records.append({
            "name":name,"system":sys,"user":user,"thinking":think,
            "rendered":rendered,"token_ids":ids,
        })
        lines.extend([
            f"static const int32_t k_lfm3_jinja_{name}[] = {{",
            "    "+", ".join(str(i) for i in ids)+",",
            "};",
        ])
        print(f"{name}: tokens={len(ids)} first={ids[:8]}",flush=True)
    lines.append("#endif")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    INC.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps({
        "upstream_model":"LiquidAI/LFM3-1.7B",
        "snapshot":HF.name,
        "official_jinja_sha256":hashlib.sha256(template_bytes).hexdigest(),
        "official_tokenizer_sha256":hashlib.sha256(tokenizer_bytes).hexdigest(),
        "oracle":"actual cached HF Jinja via transformers._compile_jinja_template + tokenizers.Tokenizer",
        "scope":"single user with optional system and thinking; no tools/multimodal/history",
        "cases":records,
        "note":"Source/tokenizer reference only, not official PyTorch weight-loaded logits",
    },indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    INC.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Generated",len(records),"actual upstream chat oracle cases",flush=True)

if __name__=="__main__":
    main()
