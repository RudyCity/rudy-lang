with open("examples/51_qwen_multitask_inference_benchmark.rdy", "r") as f:
    text = f.read()

repl = """try:
    lora_adapters = safetensors.load(lora_path)
    print('  - Loaded LoRA Adapters  :', len(lora_adapters.keys()), 'tensors from', lora_path)
except Exception:
    print('  - Loaded LoRA Adapters  : None (Missing file)')
"""
text = text.replace("lora_adapters = safetensors.load(lora_path)\nprint('  - Loaded LoRA Adapters  :', len(lora_adapters.keys()), 'tensors from', lora_path)", repl)

with open("examples/51_qwen_multitask_inference_benchmark.rdy", "w") as f:
    f.write(text)
