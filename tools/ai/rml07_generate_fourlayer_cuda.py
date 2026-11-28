"""Generate CUDA-resident graph from verified RML-05 native supervised pilot.

This is a research GPU probe. It must fail closed on silent host fallback
of logits or loss. Original pretrained model is immutable.
"""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/"tools/ai/rml05_native_4case_supervised_pilot.rdy"
TARGET=ROOT/"tools/ai/rml07_native_fourlayer_cuda_pilot.rdy"
def write():
    if TARGET.exists():raise FileExistsError("RML07_GPU_PILOT_SOURCE_ALREADY_CREATED")
    s=SOURCE.read_text(encoding="utf-8")
    old="d = safetensors.load('build/rudy_mmbert_lora/rml05_real_q15_pilot.local.safetensors')"
    new=(old+"\n"
       "assert torch.cuda.is_available(), 'RML07_CUDA_NOT_AVAILABLE'\n"
       "print('RML07_GPU_DEVICE',torch.cuda.get_device_name(0))\n"
       "for key in d:\n"
       "    d[key]=d[key].to('cuda')\n"
       "print('RML07_GPU_MEMORY_AFTER_ASSETS',torch.cuda.memory_allocated())")
    if s.count(old)!=1:raise RuntimeError("RML07_SOURCE_LOAD_ANCHOR")
    s=s.replace(old,new)
    for i in range(18,22):
        for variable in (f"qkv{i}",f"wo{i}"):
            original=f'{variable}["weight"]=d["layer{i}.base.{"qkv" if variable.startswith("qkv") else "wo"}"]'
            replacement=(original+"\n"
                f'{variable}["lora_A"]={variable}["lora_A"].to("cuda")\n'
                f'{variable}["lora_B"]={variable}["lora_B"].to("cuda")\n'
                f'{variable}["parameters"]=[{variable}["lora_A"],{variable}["lora_B"]]')
            if s.count(original)!=1:raise RuntimeError("RML07_LORA_ANCHOR:"+original)
            s=s.replace(original,replacement)
    if s.count("torch.zeros([seq_len,384])")!=4:
        raise RuntimeError("RML07_EXPECTED_FOUR_GPU_HEAD_AGGREGATIONS")
    s=s.replace("torch.zeros([seq_len,384])",
                'torch.zeros([seq_len,384]).to("cuda")')
    if s.count('    logits=classify(sample,lengths[sample])')!=1:
        raise RuntimeError("RML07_GPU_ASSERT_ANCHOR")
    s=s.replace('    logits=classify(sample,lengths[sample])',
      '    logits=classify(sample,lengths[sample])\n'
      '    assert logits[0].is_cuda() and logits[1].is_cuda() and logits[2].is_cuda(), "RML07_SILENT_GPU_LOGIT_FALLBACK"')
    if s.count('opt=torch.optim.AdamW(')!=1:
        raise RuntimeError("RML07_ADAMW_ANCHOR")
    s=s.replace('opt=torch.optim.AdamW(',
                "print('RML07_MEMORY_BEFORE_TRAIN',torch.cuda.memory_allocated())\n"
                'opt=torch.optim.AdamW(')
    s=s.replace('    value.backward()',
                '    assert value.is_cuda(),"RML07_SILENT_GPU_LOSS_FALLBACK"\n'
                '    value.backward()')
    s=s.replace('rml05_q15_real_supervised_pilot.local.safetensors',
                'rml07_q15_cuda_supervised_pilot.local.safetensors')
    s+="print('RML07_MEMORY_AFTER_TRAIN',torch.cuda.memory_allocated())\n"
    s+="print('RML07_FOUR_REAL_LORA_CUDA_SUPERVISED_PASS')\n"
    TARGET.write_text(s,encoding="utf-8")
    print("GPU code generated",TARGET,len(s))
if __name__=="__main__":write()
