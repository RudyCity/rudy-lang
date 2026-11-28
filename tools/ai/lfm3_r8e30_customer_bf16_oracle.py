#!/usr/bin/env python3
"""R8-E30: synthetic customer-support prompt cohort, upstream LiquidAI BF16 oracle.

Only official HF tokenizer/chat Jinja + offline PyTorch are used as an independent
evaluation oracle. FIRST-PARTY native Rudy queue must be evaluated SEPARATELY.
Not a real customer dataset; do not call these 'natural gold' or quality certification.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "build/lfm3_r8e8_official"
SHA_BF16 = "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"
SHA_JINJA = "f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818"
SHA_TOKENIZER = "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701"
CASES = (
    ("id_shipping", "id", "Apakah paket saya sudah dikirim? Nomor resi belum muncul."),
    ("id_refund", "id", "Barang yang datang rusak. Bagaimana cara minta pengembalian dana?"),
    ("id_stock", "id", "Apakah ukuran M warna hitam masih tersedia?"),
    ("id_checkout", "id", "Saya ingin beli dua botol, berapa totalnya termasuk ongkir?"),
    ("id_cancel", "id", "Saya salah alamat, apakah pesanan bisa dibatalkan?"),
    ("id_payment", "id", "Pembayaran saya sudah berhasil, tetapi status pesanan masih menunggu."),
    ("en_shipping", "en", "My parcel is delayed. Can you explain what I should check first?"),
    ("en_refund", "en", "The item arrived broken. What is the return process?"),
    ("en_stock", "en", "Is the medium black jacket available today?"),
    ("en_checkout", "en", "How can I estimate shipping before I pay?"),
    ("en_cancel", "en", "I entered the wrong address. Can I update it?"),
    ("en_payment", "en", "My card was charged, but the order still says pending."),
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_cases(cases=CASES):
    assert len(cases) == 12 and len({x[0] for x in cases}) == 12
    for label, language, prompt in cases:
        assert language in ("id", "en")
        assert not any(c in prompt for c in "\t\r\n")
        assert 1 <= len(prompt.encode("utf-8")) <= 256
        assert label.isascii() and label.replace("_", "").isalnum()


def make_input(path: Path) -> None:
    validate_cases()
    lines = []
    for i, (_, _, prompt) in enumerate(CASES):
        lines.append("tenant_a\t" + prompt if i % 2 == 0 else "tenant_b\t" + prompt)
        if i % 4 == 3:
            lines.append("FLUSH")
    lines.append("QUIT")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--queue-input",type=Path,required=True)
    opts=ap.parse_args()
    validate_cases()
    checkpoint=MODEL/"model.safetensors"
    if checkpoint.stat().st_size != 3457635448 or digest(checkpoint) != SHA_BF16:
        ap.error("Original upstream BF16 checkpoint absent or unverified")
    if digest(MODEL/"chat_template.jinja") != SHA_JINJA or digest(MODEL/"tokenizer.json") != SHA_TOKENIZER:
        ap.error("Official upstream template/tokenizer SHA mismatch")
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, __version__ as version
    from transformers.utils.chat_template_utils import _compile_jinja_template
    if version != "5.22.1":
        ap.error("Expected pinned Transformers 5.22.1")
    if not torch.cuda.is_available():
        ap.error("Offline BF16 independent oracle requires dedicated CUDA")
    free,_=torch.cuda.mem_get_info()
    if free < 4.5 * 2**30:
        ap.error("Insufficient GPU memory for safe independent oracle")
    tokenizer=Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    render=_compile_jinja_template((MODEL/"chat_template.jinja").read_text("utf-8"))
    torch.set_num_threads(4)
    model=AutoModelForCausalLM.from_pretrained(
        str(MODEL),trust_remote_code=True,local_files_only=True,
        dtype=torch.bfloat16,device_map="cuda:0",attn_implementation="eager")
    model.eval()
    results=[]
    with torch.inference_mode():
        for name,lang,prompt in CASES:
            rendered=render.render(
                messages=[{"role":"user","content":prompt}],tools=None,
                add_generation_prompt=True,enable_thinking=False,
                preserve_thinking=False,bos_token="<|startoftext|>",eos_token="<|im_end|>",
                raise_exception=lambda msg: (_ for _ in ()).throw(ValueError(msg)))
            ids=tokenizer.encode(rendered,add_special_tokens=False).ids
            if not 0 < len(ids) < 256:
                raise RuntimeError("unexpected Jinja prompt size")
            inp=torch.tensor([ids],dtype=torch.long,device="cuda:0")
            result=model(input_ids=inp,logits_to_keep=1,use_cache=False)
            logits=result.logits[0,-1].float()
            if logits.numel()!=128000 or not torch.isfinite(logits).all():
                raise RuntimeError("invalid full BF16 vocabulary logits")
            values,indices=torch.topk(logits,5)
            tok=int(indices[0].item())
            scores=[float(v) for v in values.tolist()]
            record={
                "id":name,"language":lang,"user_prompt":prompt,
                "official_prompt_token_ids":ids,
                "official_first_id":tok,
                "official_top5_ids":[int(x) for x in indices.tolist()],
                "official_top5_logits":scores,
                "official_top2_margin":round(scores[0]-scores[1],6),
            }
            results.append(record)
            print(name,"BF16 first id",tok,"prompt ids",len(ids),flush=True)
    make_input(opts.queue_input)
    report={
        "experiment":"R8-E30 12 synthetic realistic customer support prompts",
        "reference":"actual LiquidAI/LFM3-1.7B official BF16 24-layer pretrained checkpoint",
        "official_bf16_sha256_reverified":SHA_BF16,
        "official_jinja_sha256":SHA_JINJA,
        "official_tokenizer_sha256":SHA_TOKENIZER,
        "task":"FIRST greedy token only; not sequence-quality, factual answer or task-success gold",
        "cases":results,
        "limitations":["All 12 cases manually drafted synthetic, no natural independent human gold",
                       "Single-turn no-system no-thinking prompts only",
                       "A single first token cannot establish response quality",
                       "PyTorch is offline reference, all actual application inference must remain Rudy"],
    }
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    opts.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
