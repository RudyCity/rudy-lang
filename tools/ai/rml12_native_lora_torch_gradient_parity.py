"""Independent PyTorch autograd oracle vs Rudy native mmBERT LoRA gradients.

One real Q15 TRAIN row2, after one native optimizer step. The oracle imports
original frozen Q15 PyTorch model, applies exact native A/B weights on layers
18-21 Wqkv/Wo, and compares 16 gradient tensors. NO DEV/TEST. No optimizer
step is performed by this validator.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
CIKA=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd")
BUILD=ROOT/"build/rml12-mmbert"
MODEL=CIKA/"build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors"
TOKEN=CIKA/"build/q15a-mmbert-headonly-reflex-guardian-v5/tokenizer/tokenizer.json"
DATA=BUILD/"native-train-text-432.local.jsonl"
SOURCE=BUILD/"lora-train-step1.json"
NATIVE=BUILD/"native-grad-row2.json"
OUT=BUILD/"native-grad-row2-torch-parity.json"
PIN="cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6"

def sha(path):
 d=hashlib.sha256()
 with path.open("rb") as file:
  for chunk in iter(lambda:file.read(1<<20),b""):d.update(chunk)
 return d.hexdigest()

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--native",type=Path,default=NATIVE)
 ap.add_argument("--out",type=Path,default=OUT)
 args=ap.parse_args()
 native=args.native
 out_path=args.out
 import numpy as np
 import torch
 from torch import nn
 import torch.nn.functional as F
 from safetensors.torch import load_file

 t0=time.perf_counter()
 if out_path.exists():raise FileExistsError("RML12_ORACLE_RECEIPT_IMMUTABLE")
 if sha(MODEL)!=PIN:raise ValueError("ORIGINAL_PRETRAINED_MODEL_DRIFT")
 state=json.loads(SOURCE.read_text(encoding="utf-8"))
 trace=json.loads(native.read_text(encoding="utf-8"))
 if (state["step"]!=1 or trace["previous_lora_state_sha256"]!=sha(SOURCE) or
     trace["train_dataset_sha256"]!=sha(DATA) or
     not 0<=trace["sample_row_index"]<432):
    raise ValueError("GRADIENT_ORACLE_INPUT_DRIFT")
 row=json.loads(DATA.read_text(encoding="utf-8").splitlines()[trace["sample_row_index"]])
 if row["split"]!="train" or row["human_gold"]!=False:
    raise ValueError("ORACLE_CANNOT_USE_TEST_DEV")
 if row["id"]!=trace["sample_id"] or row["targets"]!=trace["targets"]:
    raise ValueError("ORACLE_SAMPLE_ID_OR_TARGET_DRIFT")
 torch.set_num_threads(4)
 sys.path.insert(0,str(CIKA))
 from q15m_export_and_validate import load_candidate
 candidate,_,_=load_candidate()
 candidate.eval()
 enc=candidate.base.encoder
 enc.config._attn_implementation="eager"
 for p in candidate.parameters():p.requires_grad_(False)

 class LoRA(nn.Module):
    def __init__(self,original,raw):
        super().__init__()
        self.original=original
        self.a=nn.Parameter(torch.tensor(raw["a"],dtype=torch.float32).reshape(8,original.in_features))
        self.b=nn.Parameter(torch.tensor(raw["b"],dtype=torch.float32).reshape(original.out_features,8))
    def forward(self,x):
        return self.original(x)+F.linear(F.linear(x,self.a),self.b)*2.0

 modules={}
 for i,layer in enumerate(range(18,22)):
    item=state["adapters"][i]
    if item["layer"]!=layer:raise ValueError("LAYER_ORDER_DRIFT")
    attn=enc.layers[layer].attn
    attn.Wqkv=LoRA(attn.Wqkv,item["Wqkv"])
    attn.Wo=LoRA(attn.Wo,item["Wo"])
    modules[(layer,"Wqkv")]=attn.Wqkv
    modules[(layer,"Wo")]=attn.Wo

 ids=torch.tensor([row["expected_token_ids"]],dtype=torch.long)
 mask=torch.ones_like(ids)
 if ids.shape[1]!=trace["token_count"]:raise ValueError("TOKENIZER_TRUNCATION_DRIFT")
 result=enc(input_ids=ids,attention_mask=mask).last_hidden_state
 pooled=result.mean(dim=1)
 losses=[]
 for i,name in enumerate(("sunguard__verdict","sunguard__threat","sunguard__severity")):
    scores=candidate.base.heads[name](pooled)
    losses.append(F.cross_entropy(scores,torch.tensor([row["targets"][i]])))
 loss=sum(losses)
 loss.backward()
 torch_loss=float(loss.detach().item())
 native_loss=float(trace["loss_sum_three_heads"])
 errors=[]
 records=[]
 for entry in trace["gradient_records"]:
    layer=entry["layer"];projection=entry["projection"]
    mod=modules[(layer,projection)]
    for side,key in (("A","a"),("B","b")):
        actual=getattr(mod,key).grad.detach().cpu().numpy().ravel()
        expected=np.asarray(entry["d"+side],dtype=np.float32)
        if actual.shape!=expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError("INVALID_NATIVE_GRADIENT_SHAPE_OR_FINITE")
        delta=actual.astype(np.float64)-expected.astype(np.float64)
        rms=np.linalg.norm(delta)
        refnorm=np.linalg.norm(actual.astype(np.float64))
        rell2=float(rms/max(refnorm,1e-12))
        maxabs=float(np.max(np.abs(delta)))
        records.append({
          "layer":layer,"projection":projection,"side":side,
          "elements":int(actual.size),"relative_L2":rell2,
          "max_absolute_gradient_error":maxabs,
          "gradient_oracle_L2_norm":float(refnorm),
          "pass_1e-3":rell2<=0.001,
        })
        if rell2>0.001:errors.append(f"{layer}/{projection}/{side}")
 report={
   "schema":"rudy.rml12.independent-torch-vs-native-last4-lora-gradients.v1",
   "reference":"PyTorch autograd with frozen ModernBERT base and LoRA A/B",
   "native":"Rudy manual F32 autograd with pinned original safetensors",
   "checkpoint_sha256":PIN,
   "train_dataset_sha256":sha(DATA),
   "sample_source":f"TRAIN row index {trace['sample_row_index']}",
   "sample_id":row["id"],
   "sample_length":int(ids.shape[1]),
   "native_loss":native_loss,
   "torch_loss":torch_loss,
   "loss_abs_error":abs(native_loss-torch_loss),
   "gradients":records,
   "gradient_tensors":len(records),
   "total_gradient_elements":sum(r["elements"] for r in records),
   "max_relative_L2":max(r["relative_L2"] for r in records),
   "failed_gradients":errors,
   "threshold_relative_L2":0.001,
   "duration_seconds":round(time.perf_counter()-t0,2),
   "used_DEV_TEST":False,
   "human_gold":False,
   "model_production_approved":False,
   "pass":not errors and abs(native_loss-torch_loss)<=0.001
 }
 with out_path.open("x",encoding="utf-8") as f:
  f.write(json.dumps(report,indent=2))
  f.write(chr(10))
 print(json.dumps({k:v for k,v in report.items() if k!="gradients"},indent=2))
 for v in records:print(f"GRAD {v['layer']}/{v['projection']}/{v['side']} relL2={v['relative_L2']:.7g} maxabs={v['max_absolute_gradient_error']:.7g}")
 return 0 if report["pass"] else 1

if __name__=="__main__":sys.exit(main())
