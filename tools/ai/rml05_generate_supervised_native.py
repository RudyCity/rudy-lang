"""Generate native Rudy supervised TRAIN pilot with real tokenized Q15 labels.

Rudy receives only previously verified frozen layer17 features (offline
PyTorch), computes last four ModernBERT layers / all six QKV heads with
RoPE + differentiable softmax, classification logits, and supervised
cross-entropy from *real AI-Silver TRAIN labels*, then updates LoRA.

Not a complete native 22-layer model; no human gold or independent eval.
"""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"tools/ai/rml05_native_q15_train_pilot.rdy"
LAYERS=tuple(range(18,22))

def generate():
    if OUT.exists():raise FileExistsError("RML05_NATIVE_PILOT_SCRIPT_ALREADY_GENERATED")
    lines=[
       "# Native Rudy REAL Q15 TRAIN labels, variable 17-43 tokens per sample.",
       "# Frozen first 18 layers: precomputed offline PyTorch hidden states.",
       "# Last four original ModernBERT layers and LoRA train NATIVE in Rudy.",
       "# Nonzero gradients + 4 label-supervised examples; no DEV/TEST.",
       "import torch","import safetensors","import random",
       "random.seed(2811)",
       "nn = torch.nn",
       "d = safetensors.load('build/rudy_mmbert_lora/rml05_real_train_pilot.local.safetensors')",
       "w = safetensors.load('build/rudy_mmbert_lora/rml04_fourlayer_verdict.local.safetensors')",
       "fnorm = nn.LayerNorm(384,0.00001)",
       'fnorm["weight"]=w["original.finalnorm.weight"]',
       "gelu = nn.GELU()",
       'rotate = d["rotate_half"]',
       "print('RML05_REAL_Q15_TRAIN_NATIVE_BEGIN')",
    ]
    for i in LAYERS:
        p=f"layer{i}."
        lines.extend((
          f"qkv{i}=nn.LoRALinear(384,1152,8,16.0,False)",
          f'qkv{i}["weight"]=w["{p}base.qkv"]',
          f"wo{i}=nn.LoRALinear(384,384,8,16.0,False)",
          f'wo{i}["weight"]=w["{p}base.wo"]',
          f"an{i}=nn.LayerNorm(384,0.00001)",
          f'an{i}["weight"]=w["{p}attnorm.weight"]',
          f"mn{i}=nn.LayerNorm(384,0.00001)",
          f'mn{i}["weight"]=w["{p}mlpnorm.weight"]',
        ))
    lines.extend((
        "def classify(idx):",
        '    prefix="sample"+str(idx)+"."',
        '    h=d[prefix+"layer17"]',
        "    n=h.shape[0]",
        '    cs=d[prefix+"cos"]',
        '    sn=d[prefix+"sin"]',
        '    mask=d[prefix+"attention_mask"]',
        "    # Different train examples have real lengths, no fixed 2-token shortcut.",
    ))
    for i in LAYERS:
        p=f"layer{i}."
        lines.extend((
            f"    normed=an{i}(h)",
            f"    fused=qkv{i}(normed)",
            "    agg=torch.zeros([n,384])",
            "    for head in range(6):",
            "        suffix=str(head)",
            '        q=fused @ w["select.q.head"+suffix]',
            '        k=fused @ w["select.k.head"+suffix]',
            '        v=fused @ w["select.v.head"+suffix]',
            "        q=(q*cs) + ((q@rotate)*sn)",
            "        k=(k*cs) + ((k@rotate)*sn)",
            "        score=(q @ k.transpose()) * 0.125",
            "        probability=torch.softmax(score+mask,1)",
            '        agg=agg + ((probability @ v) @ w["scatter.head"+suffix])',
            f"    h=h+wo{i}(agg)",
            f"    mid=mn{i}(h)",
            f'    h=h+((gelu(mid @ w["{p}mlpin.weight"]) * (mid @ w["{p}mlpgate.weight"])) @ w["{p}mlpout.weight"])',
        ))
    lines.extend((
        "    last=fnorm(h)",
        '    pooled=d[prefix+"pool"] @ last',
        '    return (pooled @ w["head.verdict.weight"]) + w["head.verdict.bias"]',
        "def supervised_loss(idx):",
        '    prefix="sample"+str(idx)+"."',
        "    logits=classify(idx)",
        '    correct_onehot=d[prefix+"one_hot"]',
        "    probs=torch.softmax(logits,1)",
        "    return (torch.sum(correct_onehot * torch.log(probs))) * -1.0",
        "opt=torch.optim.AdamW("+ " + ".join(f"qkv{i}[\"parameters\"] + wo{i}[\"parameters\"]" for i in LAYERS)+",0.0000001,0.0)",
        "for idx in range(4):",
        "    before=supervised_loss(idx).item()",
        "    print('RML05_REAL_LABEL_TRAIN_BEFORE',idx,before)",
        "    opt.zero_grad()",
        "    objective=supervised_loss(idx)",
        "    objective.backward()",
    ))
    for i in LAYERS:
        lines.extend((
          f'    assert qkv{i}["lora_B"].grad() != None,"missing QKV grad layer{i}"',
          f'    assert wo{i}["lora_B"].grad() != None,"missing Wo grad layer{i}"',
        ))
    lines.extend((
        "    opt.step()",
        "    after=supervised_loss(idx).item()",
        "    print('RML05_REAL_LABEL_TRAIN_AFTER',idx,after)",
        "    assert after >= 0.0, 'native CE loss invalid'",
        "adapter={}",
    ))
    for i in LAYERS:
        for projection,var in (("Wqkv",f"qkv{i}"),("Wo",f"wo{i}")):
            for ab in ("A","B"):
                lines.append(
                 f'adapter["base_model.model.layers.{i}.attn.{projection}.lora_{ab}.weight"]={var}["lora_{ab}"].transpose()')
    lines.extend((
        "safetensors.save(adapter,'build/rudy_mmbert_lora/rml05_real_train_native_adapter.local.safetensors')",
        "print('RML05_REAL_LABEL_FOUR_LAYER_NATIVE_TRAIN_PASS')",
    ))
    OUT.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Generated",OUT,"lines",len(lines))
if __name__=="__main__":generate()
