"""Strict CUDA variant of current RML05 4-case Q15 supervised pilot.
Uses unique research output names to avoid concurrent workspace changes.
Rejects a CPU fallback for pooled/logit outputs.
"""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"tools/ai/rml05_native_q15_train_pilot.rdy"
OUT=ROOT/"tools/ai/rml07_q15_cuda_strict_20261103.rdy"

def build():
    if OUT.exists():raise FileExistsError("RML07_STRICT_GPU_SOURCE_ALREADY_CREATED")
    s=BASE.read_text(encoding="utf-8")
    anchor="w = safetensors.load('build/rudy_mmbert_lora/rml04_fourlayer_verdict.local.safetensors')"
    if s.count(anchor)!=1:raise RuntimeError("RML07_SOURCE_CHANGED")
    additions=[
      'assert torch.cuda.is_available(), "RML07_GPU_ABSENT"',
      'print("RML07_GPU_ACTUAL",torch.cuda.get_device_name())',
      'd["rotate_half"].to_gpu()',
    ]
    for j in range(4):
        for f in ("layer17","cos","sin","attention_mask","pool","one_hot","oracle"):
            additions.append(f'd["sample{j}.{f}"].to_gpu()')
    keys=["original.finalnorm.weight","head.verdict.weight","head.verdict.bias"]
    for i in range(18,22):
        keys.extend(f"layer{i}.{part}" for part in (
          "base.qkv","base.wo","attnorm.weight","mlpnorm.weight",
          "mlpin.weight","mlpgate.weight","mlpout.weight"))
    for i in range(6):
        keys.append(f"scatter.head{i}")
        for kind in ("q","k","v"):
            keys.append(f"select.{kind}.head{i}")
    additions.extend(f'w["{key}"].to_gpu()' for key in keys)
    s=s.replace(anchor,anchor+"\n"+"\n".join(additions),1)
    before="def classify(idx):"
    if s.count(before)!=1:raise RuntimeError("RML07_CLASSIFY_ANCHOR")
    moves=['fnorm["weight"].to_gpu()']
    for i in range(18,22):
        for var in (f"qkv{i}",f"wo{i}"):
            moves.append(f'{var}["weight"].to_gpu()')
            moves.append(f'for param in {var}["parameters"]: param.to_gpu()')
        for var in (f"an{i}",f"mn{i}"):
            moves.append(f'{var}["weight"].to_gpu()')
    s=s.replace(before,"\n".join(moves)+"\n"+before,1)
    old='    return (pooled @ w["head.verdict.weight"]) + w["head.verdict.bias"]'
    if s.count(old)!=1:raise RuntimeError("RML07_LOGITS_ANCHOR")
    s=s.replace(old,(
      '    assert pooled.is_cuda(), "RML07_GPU_POOLED_FALLBACK"\n'
      '    logits=(pooled @ w["head.verdict.weight"]) + w["head.verdict.bias"]\n'
      '    assert logits.is_cuda(), "RML07_GPU_LOGITS_FALLBACK"\n'
      '    return logits'),1)
    for original,assertion in (
        ('    h=d[prefix+"layer17"]',
         '    assert h.is_cuda(), "RML07_GPU_INPUT_HOST_FALLBACK"'),
        ('    cs=d[prefix+"cos"]',
         '    assert cs.is_cuda(), "RML07_GPU_ROPE_COS_HOST_FALLBACK"'),
        ('    sn=d[prefix+"sin"]',
         '    assert sn.is_cuda(), "RML07_GPU_ROPE_SIN_HOST_FALLBACK"'),
    ):
        if s.count(original)!=1:raise RuntimeError("RML07_STRICT_DEVICE_GUARD_MISSING")
        s=s.replace(original,original+"\n"+assertion)
    softmax='        probability=torch.softmax(score+mask,1)'
    if s.count(softmax)!=4:raise RuntimeError("RML07_STRICT_EXPECT_FOUR_SOFTMAXES")
    s=s.replace(softmax,softmax+"\n"+
                '        assert probability.is_cuda(), "RML07_GPU_SOFTMAX_HOST_FALLBACK"')
    s=s.replace("RML05_REAL_LABEL_FOUR_LAYER_NATIVE_TRAIN_PASS",
                "RML07_GPU_FOUR_LAYER_SUPERVISED_PASS")
    s=s.replace("rml05_real_train_native_adapter.local.safetensors",
                "rml07_cuda_strict_adapter_20261103.local.safetensors")
    OUT.write_text(s,encoding="utf-8")
    print("GENERATED_RML07_CUDA",len(moves),len(keys))
if __name__=="__main__":build()
