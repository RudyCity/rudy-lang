"""RML-05 checkpoint/resume exact-optimizer-state differential generator.

Prove full-state resumability of GPU-native Rudy AdamW: first two real
Q15 TRAIN cases in process A, save LoRA A/B + 16 moments M and V + step,
then resume remaining two cases in process B. Final adapter must match
byte-for-byte an uninterrupted four-step Rudy run.

No Q15 TEST/DEV or human-gold. No pretense of full 432 corpus training.
"""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/"tools/ai/rml07_native_fourlayer_cuda_pilot.rdy"
A=ROOT/"tools/ai/rml05_native_resume_part_a.rdy"
B=ROOT/"tools/ai/rml05_native_resume_part_b.rdy"
STATE="build/rudy_mmbert_lora/rml05_resume_optimizer_A.local.safetensors"
ADAPTER="build/rudy_mmbert_lora/rml05_resume_full4.local.safetensors"
MODULES=[f"{p}{i}" for i in range(18,22) for p in ("qkv","wo")]

def make():
    if A.exists() or B.exists():raise FileExistsError("RML05_RESUME_SOURCE_ALREADY_CREATED")
    script=SOURCE.read_text(encoding="utf-8")
    setup_end=script.index("initial_total=0.0")
    optimizer_start=script.index("params=qkv18[")
    train_start=script.index("for sample in range(4):\n    opt.zero_grad()")
    train_end=script.index("final_total=0.0",train_start)
    setup=script[:setup_end]
    optdef=script[optimizer_start:train_start]
    block=script[train_start:train_end]
    if block.count("opt.step()")!=1 or len(MODULES)!=8:
        raise RuntimeError("RML05_RESUME_UNEXPECTED_TRAIN_BLOCK")
    half_a=block.replace("for sample in range(4):","for sample in range(2):",1)
    half_b=block.replace("for sample in range(4):","for sample in range(2,4):",1)
    state_a=(
        "checkpoint={}\n"
    )
    for module in MODULES:
        for ab in ("A","B"):
            state_a+=(
                f'checkpoint["adapter.{module}.{ab}"]={module}["lora_{ab}"]\n'
            )
    state_a+="for i in range(16):\n"
    state_a+='    checkpoint["optimizer.m."+str(i)]=opt["m"][i]\n'
    state_a+='    checkpoint["optimizer.v."+str(i)]=opt["v"][i]\n'
    state_a+='checkpoint["optimizer.step_count"]=torch.tensor([opt["step_count"]])\n'
    state_a+=f"safetensors.save_f64(checkpoint,'{STATE}')\n"
    state_a+="print('RML05_RUDY_ADAMW_CHECKPOINT_A_PASS')\n"
    A.write_text(setup+optdef+half_a+state_a,encoding="utf-8")
    restore=f"ck=safetensors.load('{STATE}')\n"
    for module in MODULES:
        restore+=(
            f'{module}["lora_A"]=ck["adapter.{module}.A"].to("cuda")\n'
            f'{module}["lora_A"].requires_grad_(True)\n'
            f'{module}["lora_B"]=ck["adapter.{module}.B"].to("cuda")\n'
            f'{module}["lora_B"].requires_grad_(True)\n'
            f'{module}["parameters"]=[{module}["lora_A"],{module}["lora_B"]]\n'
        )
    # The current optimizer was instantiated over old param tensors.
    # Restore to the new parameter set with exactly the original ordering.
    param=" + ".join(f'{module}["parameters"]' for module in MODULES)
    restore+=f'params={param}\n'
    restore+='opt=torch.optim.AdamW(params,0.0000002,0.0)\n'
    restore+='opt["m"]=[ck["optimizer.m."+str(i)].to("cuda") for i in range(16)]\n'
    restore+='opt["v"]=[ck["optimizer.v."+str(i)].to("cuda") for i in range(16)]\n'
    restore+='opt["step_count"]=int(ck["optimizer.step_count"].item())\n'
    restore+='assert opt["step_count"]==2,"RML05_RESUME_STEP_COUNT_NOT_TWO"\n'
    final="adapter={}\n"
    for i in range(18,22):
        for projection,variable in (("Wqkv",f"qkv{i}"),("Wo",f"wo{i}")):
            for ab in ("A","B"):
                final+=(
                   f'adapter["base_model.model.layers.{i}.attn.{projection}.lora_{ab}.weight"]'
                   f'={variable}["lora_{ab}"].transpose()\n'
                )
    final+=f"safetensors.save(adapter,'{ADAPTER}')\n"
    final+="print('RML05_RUDY_ADAMW_RESTART_B_PASS')\n"
    B.write_text(setup+restore+half_b+final,encoding="utf-8")
    print("generated A and B",len(A.read_bytes()),len(B.read_bytes()))
if __name__=="__main__":make()
