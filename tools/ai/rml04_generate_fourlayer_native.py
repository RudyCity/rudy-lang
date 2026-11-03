"""Generate native Rudy last-four-layer Q15 LoRA classifier forward/backward.

Every transformer op, softmax and 11-head-compatible native forward runs
in Rudy. Frozen layer0-17 activation comes from original checkpoint oracle.
This is synthetic logits target and REAL 4-layer gradient, not Q15 corpus.
"""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"tools/ai/rml04_native_fourlayer_verdict.rdy"
LAYERS=tuple(range(18,22))

def generate():
    if OUT.exists():raise FileExistsError("RML04_FOUR_LAYER_NATIVE_SOURCE_ALREADY_FROZEN")
    lines=[
       "# Native Rudy C11 four real Q15 ModernBERT blocks with rank8 LoRA.",
       "# Full six-head QKV RoPE softmax/MLP gradient from SunGuard verdict.",
       "# Frozen layer0-17 hidden input, synthetic target (NO dataset/gold).",
       "import torch","import safetensors","import random",
       "random.seed(2188)",
       "nn = torch.nn",
       "d = safetensors.load('build/rudy_mmbert_lora/rml04_fourlayer_verdict.local.safetensors')",
       'x=d["input.layer17"]',
       'target=d["target.synthetic_verdict"]',
       "mse=nn.MSELoss()",
       "gelu=nn.GELU()",
       "fnorm=nn.LayerNorm(384,0.00001)",
       'fnorm["weight"]=d["original.finalnorm.weight"]',
    ]
    for i in LAYERS:
        p=f"layer{i}."
        lines.extend((
            f"qkv{i}=nn.LoRALinear(384,1152,8,16.0,False)",
            f'qkv{i}["weight"]=d["{p}base.qkv"]',
            f"wo{i}=nn.LoRALinear(384,384,8,16.0,False)",
            f'wo{i}["weight"]=d["{p}base.wo"]',
            f"an{i}=nn.LayerNorm(384,0.00001)",
            f'an{i}["weight"]=d["{p}attnorm.weight"]',
            f"mn{i}=nn.LayerNorm(384,0.00001)",
            f'mn{i}["weight"]=d["{p}mlpnorm.weight"]',
        ))
    lines.extend(("def classify():","    h=x"))
    for i in LAYERS:
        p=f"layer{i}."
        lines.extend((
            f"    normed=an{i}(h)",
            f"    fused=qkv{i}(normed)",
            "    agg=torch.zeros([2,384])",
            "    for head in range(6):",
            "        suffix=str(head)",
            '        q=fused @ d["select.q.head"+suffix]',
            '        k=fused @ d["select.k.head"+suffix]',
            '        v=fused @ d["select.v.head"+suffix]',
            f'        q=(q.reshape([1,128]) @ d["{p}rope.matrix"]).reshape([2,64])',
            f'        k=(k.reshape([1,128]) @ d["{p}rope.matrix"]).reshape([2,64])',
            "        probs=torch.softmax((q @ k.transpose()) * 0.125,1)",
            '        agg=agg + ((probs @ v) @ d["scatter.head"+suffix])',
            f"    h=h+wo{i}(agg)",
            f"    mid=mn{i}(h)",
            f'    h=h+((gelu(mid @ d["{p}mlpin.weight"]) * (mid @ d["{p}mlpgate.weight"])) @ d["{p}mlpout.weight"])',
        ))
    lines.extend((
        "    h=fnorm(h)",
        '    pool=d["pool"] @ h',
        '    return (pool @ d["head.verdict.weight"]) + d["head.verdict.bias"]',
        "logits=classify()",
        'parity=mse(logits,d["oracle.verdict"]).item()',
        "print('RML04_FOURLAYER_ORACLE_MSE',parity)",
        'assert parity < 0.001,"RML04_FOURLAYER_ORIGINAL_Q15_MISMATCH"',
        "initial=mse(logits,target).item()",
        "print('RML04_FOURLAYER_INITIAL_LOSS',initial)",
    ))
    params=" + ".join(f"qkv{i}[\"parameters\"] + wo{i}[\"parameters\"]" for i in LAYERS)
    lines.append(f"opt=torch.optim.AdamW({params},0.0000001,0.0)")
    lines.extend((
        "for step in range(5):",
        "    opt.zero_grad()",
        "    prediction=classify()",
        "    loss=mse(prediction,target)",
        "    loss.backward()",
    ))
    for i in LAYERS:
        lines.extend((
            f'    assert qkv{i}["lora_B"].grad() != None,"missing fused QKV grad layer{i}"',
            f'    assert wo{i}["lora_B"].grad() != None,"missing Wo grad layer{i}"',
        ))
    lines.extend((
        "    opt.step()",
        "final=mse(classify(),target).item()",
        "print('RML04_FOURLAYER_FINAL_LOSS',final)",
        'assert final < initial,"RML04_FOURLAYER_LOSS_NOT_IMPROVED"',
    ))
    for i in LAYERS:
        p=f"layer{i}."
        lines.extend((
            f'assert mse(qkv{i}["weight"],d["{p}base.qkv"]).item() == 0.0,"RML04_BASE_QKV_DRIFT_{i}"',
            f'assert mse(wo{i}["weight"],d["{p}base.wo"]).item() == 0.0,"RML04_BASE_WO_DRIFT_{i}"',
        ))
    lines.append("adapter={}")
    for i in LAYERS:
        for projection,variable in (("Wqkv",f"qkv{i}"),("Wo",f"wo{i}")):
            for ab in ("A","B"):
                lines.append(
                  f'adapter["base_model.model.layers.{i}.attn.{projection}.lora_{ab}.weight"] = {variable}["lora_{ab}"].transpose()'
                )
    lines.extend((
        "safetensors.save(adapter,'build/rudy_mmbert_lora/rml04_fourlayer_native_peft.local.safetensors')",
        "print('RML04_FOUR_REAL_LAYERS_SUNGUARD_LORA_BACKWARD_PASS')",
    ))
    OUT.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("RML04_FOURLAYER_GENERATED",OUT,"lines",len(lines))
if __name__=="__main__":generate()
