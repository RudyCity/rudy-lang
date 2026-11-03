#!/usr/bin/env python3
"""Extract original BF16 tied head from pinned safetensors for Rudy C ablation."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[2]
CHECKPOINT=ROOT/"build/lfm3_r8e8_official/model.safetensors"
EXPECTED="135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"
OUT=ROOT/"build/e33f3_head_evidence"
def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
 return h.hexdigest()
def main():
 import torch
 from safetensors import safe_open
 if sha(CHECKPOINT)!=EXPECTED:raise RuntimeError("wrong BF16 model")
 OUT.mkdir(parents=True,exist_ok=True)
 with safe_open(CHECKPOINT,framework="pt",device="cpu") as f:
  weight=f.get_tensor("model.embed_tokens.weight")
  if tuple(weight.shape)!=(128000,2048) or weight.dtype!=torch.bfloat16:
   raise RuntimeError("unknown official head shape or dtype")
  path=OUT/"original_bf16_tied_head_128k_x_2048.raw"
  # View raw BF16 16-bit bits, not a conversion to signed values.
  weight.contiguous().view(torch.int16).numpy().view("<u2").tofile(path)
 if path.stat().st_size!=128000*2048*2:raise RuntimeError("head size mismatch")
 d={"status":"EXTRACTED_BF16_ORIGINAL_WEIGHT_NOT_A_RELEASE_ARTIFACT",
    "source_sha256":EXPECTED,"source_key":"model.embed_tokens.weight",
    "shape":[128000,2048],"dtype":"bfloat16","file":str(path.relative_to(ROOT)),
    "file_sha256":sha(path),
    "original_model_modified":False}
 (OUT/"head_manifest.json").write_text(json.dumps(d,indent=2)+"\n","utf-8")
 print("BF16_HEAD_EXTRACT_OK",d["file_sha256"],flush=True)
if __name__=="__main__":main()
