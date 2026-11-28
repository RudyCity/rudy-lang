from pathlib import Path
p=Path("tools/ai/rml05_generate_resume_proof.py")
s=p.read_text(encoding="utf-8")
old='''            f'{module}["lora_A"]=ck["adapter.{module}.A"].to("cuda")\\n'
            f'{module}["lora_B"]=ck["adapter.{module}.B"].to("cuda")\\n'
'''
new='''            f'{module}["lora_A"]=ck["adapter.{module}.A"].to("cuda")\\n'
            f'{module}["lora_A"].requires_grad_(True)\\n'
            f'{module}["lora_B"]=ck["adapter.{module}.B"].to("cuda")\\n'
            f'{module}["lora_B"].requires_grad_(True)\\n'
'''
if s.count(old)!=1:raise RuntimeError("RESUME_GRAD_PATCH_ANCHOR")
p.write_text(s.replace(old,new),encoding="utf-8")
print("restore explicitly flags PEFT LoRA leaf tensors as trainable")
