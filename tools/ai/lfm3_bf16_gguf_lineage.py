#!/usr/bin/env python3
"""R8-E8 verify original BF16 pretrained vs Rudy GGUF quantization lineage.

This is a per-row numerical provenance check, not official output-logit parity.
Strictly read-only original official safetensors and original GGUF; never
materialize a full 1.7B F32 weight copy.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import gguf
from gguf.quants import dequantize
from safetensors import safe_open

BF16=Path("build/lfm3_r8e8_official/model.safetensors")
GGUF=Path("G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf")
OUT=Path("docs/audits/2026-11-02-rudy-r8e8-bf16-gguf-embedding-lineage.json")
IDS=[0,1,5922,41619,35808,124900,124899]

def main():
    if BF16.stat().st_size!=3457635448 or GGUF.stat().st_size!=1099627808:
        raise RuntimeError("Source checkpoint byte sizes differ from verified baseline")
    rdr=gguf.GGUFReader(str(GGUF))
    weight=next(t for t in rdr.tensors if t.name=="token_embd.weight")
    record=[]
    with safe_open(str(BF16),framework="pt",device="cpu") as f:
        names=list(f.keys())
        official=f.get_slice("model.embed_tokens.weight")
        if official.get_shape()!=[128000,2048]:
            raise RuntimeError("Incorrect BF16 embedding shape")
        layers={int(k.split(".")[2]) for k in names if k.startswith("model.layers.")}
        if layers!=set(range(24)):
            raise RuntimeError("Missing official BF16 layer")
        for token in IDS:
            original=official[token:token+1].float().numpy().reshape(-1)
            quant=np.asarray(dequantize(weight.data[token],weight.tensor_type),
                            dtype=np.float32).reshape(-1)
            err=original-quant
            cos=float(np.dot(original,quant)/
                      (np.linalg.norm(original)*np.linalg.norm(quant)))
            rms=float(np.sqrt(np.mean(np.asarray(err,dtype=np.float64)**2)))
            record.append({"token_id":token,"cosine_similarity":cos,"rmse_f32":rms,
                           "max_abs_error_f32":float(np.max(np.abs(err)))})
            print(f"token={token} cosine={cos:.8f} rmse={rms:.8g}",flush=True)
            if not np.isfinite(cos) or cos<0.995:
                raise RuntimeError(f"Checkpoint lineage mismatch at token {token}")
    report={
        "official_model":"LiquidAI/LFM3-1.7B",
        "official_checkpoint_bytes":BF16.stat().st_size,
        "verified_lfs_sha256":"135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330",
        "source":"HuggingFace model tree lfs.oid, not xetHash/ETag",
        "gguf_bytes":GGUF.stat().st_size,
        "bf16_tensor_count":len(names),"gguf_tensor_count":len(rdr.tensors),
        "bf16_24_layers_present":True,
        "rows":record,
        "all_lineage_checks_pass":True,
        "scope_note":"BF16 checkpoint and Q4_K_M GGUF numerical lineage only, NOT official output-logit parity or commercial approval",
    }
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("LINEAGE_PASS",len(record),"rows",flush=True)

if __name__=="__main__":
    main()
