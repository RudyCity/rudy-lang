"""Strict CUDA Q15 real pretrained Q/K LoRA backward differential probe.

Copies the already verified layer21/h0 Rudy-native RoPE -> softmax
-> MSE -> AdamW script with pinned pretrained Q15 weight, and adds
explicit CUDA tensor residence on Q/K, attention and LoRA-B gradients.
The numerical oracle is unchanged and only math is performed in Rudy.
All outputs are isolated from the old CPU proof and from concurrent work.
"""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/"tools/ai/rml04_native_qk_attention_gradient.rdy"
NEW=ROOT/"tools/ai/rml09_cuda_q15_qk_gradient_20261103.rdy"
if NEW.exists():raise FileExistsError("RML09_QK_CUDA_ALREADY_GENERATED")
s=OLD.read_text(encoding="utf-8")
anchor="d = safetensors.load('build/rudy_mmbert_lora/rml04_qk_gradient.local.safetensors')"
if s.count(anchor)!=1:raise RuntimeError("RML09_SOURCE_DRIFT")
s=s.replace(anchor,
    anchor+"\n"
    'assert torch.cuda.is_available(), "RML09_CUDA_UNAVAILABLE"\n'
    'for key in d: d[key].to_gpu()\n'
    'print("RML09_Q15_CUDA_NATIVE_GPU",torch.cuda.get_device_name())',1)
anchor2='layer["weight"] = d["Wqkv.weight"]'
if s.count(anchor2)!=1:raise RuntimeError("RML09_LAYER_MODULE_CHANGED")
s=s.replace(anchor2,anchor2+"\n"
    'layer["weight"].to_gpu()\n'
    'for param in layer["parameters"]: param.to_gpu()',1)
anchor3='norm["weight"] = d["attnorm.weight"]'
if s.count(anchor3)!=1:raise RuntimeError("RML09_NORM_SOURCE_CHANGED")
s=s.replace(anchor3,anchor3+"\n"+'norm["weight"].to_gpu()',1)
anchor4='    scores = torch.softmax(scores,1)'
if s.count(anchor4)!=1:raise RuntimeError("RML09_SOFTMAX_SOURCE_CHANGED")
s=s.replace(anchor4,anchor4+"\n"
    '    assert scores.is_cuda(), "RML09_SOFTMAX_NOT_CUDA_RESIDENT"',1)
anchor5='    return scores @ d["fixed.v"]'
if s.count(anchor5)!=1:raise RuntimeError("RML09_ATTENTION_SOURCE_CHANGED")
s=s.replace(anchor5,anchor5.replace("return ","out = ")+"\n"
    '    assert out.is_cuda(), "RML09_ATTENTION_HOST_FALLBACK"\n'
    '    return out',1)
s=s.replace("RML04_REAL_QK_ROPE_SOFTMAX_LORA_BACKWARD_PASS",
            "RML09_Q15_CUDA_QK_LORA_BACKWARD_PASS")
s=s.replace("rml04_native_first_gradient.local.safetensors",
            "rml09_cuda_native_first_gradient_20261103.local.safetensors")
s=s.replace("rml04_attention_qk_native_adapter.local.safetensors",
            "rml09_cuda_qk_native_adapter_20261103.local.safetensors")
NEW.write_text(s,encoding="utf-8")
print("RML09_CREATED",NEW,len(s))
