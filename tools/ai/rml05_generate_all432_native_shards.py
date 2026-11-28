"""Generate restartable native Rudy CUDA 432 TRAIN-sample LoRA shards.

Uses verified Q15 v5 source, real 432 AI Silver TRAIN labels,
read-only offline encoder0..17 activations; Rudy processes layers18..21
and three SunGuard CE heads using persistent AdamW F64 checkpoints.

Emits 12 *36-step* native Rudy programs, not a Python training wrapper.
Preserves optimizer state, LoRA A/B, and step count exactly across
process restarts. No model promotion, no DEV/TEST / human gold.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA

ROOT=Path(__file__).resolve().parents[2]
ORIGINAL=ROOT/"tools/ai/rml07_native_fourlayer_cuda_pilot.rdy"
BANK=ROOT/"build/rudy_mmbert_lora/rml05_all432_frozen_bank"
OUT=ROOT/"build/rudy_mmbert_lora/rml05_full432_native_segments"
MODULES=[f"{p}{i}" for i in range(18,22) for p in ("qkv","wo")]
CHUNK=36
N=432

def generate():
    if OUT.exists():raise FileExistsError("RML05_FULL_CORPUS_SHARDS_ALREADY_FROZEN")
    index=json.loads((BANK/"all432_manifest.local.json").read_text(encoding="utf-8"))
    if (index["schema"]!="rudy.rml05.432-only-frozen-real-q15-encoder-lastfour-training.v1"
        or index["original_parent_sha256"]!=CHECKPOINT_SHA
        or index["total_train_rows"]!=N or index["dev_test_rows"]!=0):
        raise ValueError("RML05_UNVERIFIED_FULL_CORPUS")
    if (checksum(BANK/"base_4layer_weights.local.safetensors")!=
        index["shared_weight_sha256"] or
        checksum(BANK/"q15_432_frozen_17layer_activations.local.safetensors")!=
        index["activation_sha256"]):
        raise RuntimeError("RML05_FULL_CORPUS_CONTENT_CHANGED")
    src=ORIGINAL.read_text(encoding="utf-8")
    setup=src[:src.index("initial_total=0.0")]
    replacements=[
      ("rml05_real_q15_pilot.local.safetensors",
       "rml05_all432_frozen_bank/base_4layer_weights.local.safetensors"),
      ("# Frozen 18-layer inputs vary per supervised TRAIN example",
       "# Frozen layer17 inputs come from all 432 authenticated Q15 TRAIN IDs"),
      ('h=d[key+"input.layer17"]','h=cases[key+"input.layer17"]'),
      ('d[key+"rope.matrix"]','get_rope(seq_len)'),
      ('d[key+"pool"]','cases[key+"pool"]'),
      ('d[key+"label.verdict"]','cases[key+"label.verdict"]'),
      ('d[key+"label.threat"]','cases[key+"label.threat"]'),
      ('d[key+"label.severity"]','cases[key+"label.severity"]'),
      ('lengths=[15, 12, 28, 28]','# dynamic case lengths are read from frozen shapes'),
      ('classify(sample,lengths[sample])','classify(sample,case_len(sample))'),
    ]
    for before,after in replacements:
        if before not in setup:raise RuntimeError("RML05_MISSING_NATIVE_SOURCE_ANCHOR:"+before)
        setup=setup.replace(before,after)
    # Single large tensor bank on GPU: layer17 features/labels only (~MB),
    # with 36 reusable RoPE lengths loaded lazily per process.
    load='d = safetensors.load(\'build/rudy_mmbert_lora/rml05_all432_frozen_bank/base_4layer_weights.local.safetensors\')'
    if setup.count(load)!=1:raise RuntimeError("RML05_COMMON_LOAD_ANCHOR")
    setup=setup.replace(load,load+"\n"+
      "cases=safetensors.load('build/rudy_mmbert_lora/rml05_all432_frozen_bank/q15_432_frozen_17layer_activations.local.safetensors')")
    hook="for key in d:\n    d[key]=d[key].to('cuda')"
    if setup.count(hook)!=1:raise RuntimeError("RML05_CUDA_COPY_ANCHOR")
    setup=setup.replace(hook,hook+"\n"+
      "for key in cases:\n    cases[key]=cases[key].to('cuda')")
    target="def classify(sample,seq_len):"
    get_rope=(
       "rope_cache={}\n"
       "def case_len(sample):\n"
       '    return cases["case"+str(sample)+".input.layer17"].shape()[0]\n'
       "def get_rope(seq_len):\n"
       "    key=str(seq_len)\n"
       "    if key not in rope_cache:\n"
       "        path='build/rudy_mmbert_lora/rml05_all432_frozen_bank/rope_by_seq_len/rope_'+key+'.safetensors'\n"
       '        rope_cache[key]=safetensors.load(path)["rope"].to("cuda")\n'
       "    return rope_cache[key]\n"
    )
    if setup.count(target)!=1:raise RuntimeError("RML05_NATIVE_CLASSIFIER_ANCHOR")
    setup=setup.replace(target,get_rope+target)
    if setup.count('get_rope(seq_len)')!=9:raise RuntimeError("RML05_ALL_ROTARY_BRANCHES_REQUIRED")
    if 'lengths[sample]' in setup or 'rml05_real_q15_pilot.local.safetensors' in setup:
        raise RuntimeError("RML05_HARDCODED_SHORT_PILOT_LEFTOVER")
    OUT.mkdir(parents=True,exist_ok=False)
    params=" + ".join(f'{name}["parameters"]' for name in MODULES)
    manifest={"schema":"rudy.rml05.frozen-native-all432-adamw-segments.v1",
       "source_sha256":checksum(ORIGINAL),"input_manifest_sha256":checksum(BANK/"all432_manifest.local.json"),
       "train_rows":N,"rows_per_shard":CHUNK,"number_of_shards":N//CHUNK,
       "all_samples_ai_silver_only":True,
       "dev_test_used":False,"human_gold":False,
       "native_trainable_layers":[18,19,20,21],
       "optimizer":"native AdamW, lr 2e-7",
       "checkpoint":"opt-in F64 LoRA and optimizer m/v/step between shards",
       "native_binary_required":"RML05 rebuilt isolated C11 with save_f64",
       "shards":[],"production_approved":False}
    for shard in range(N//CHUNK):
        start=shard*CHUNK
        end=start+CHUNK
        state_after=f"build/rudy_mmbert_lora/rml05_full432_native_segments/shard_{shard:02}_state_f64.local.safetensors"
        adapter_after=f"build/rudy_mmbert_lora/rml05_full432_native_segments/shard_{shard:02}_adapter_f32.local.safetensors"
        s=setup+"\n"
        if shard:
            prev=f"build/rudy_mmbert_lora/rml05_full432_native_segments/shard_{shard-1:02}_state_f64.local.safetensors"
            s+=f"checkpoint=safetensors.load('{prev}')\n"
            for module in MODULES:
                for ab in ("A","B"):
                    s+=f'{module}["lora_{ab}"]=checkpoint["adapter.{module}.{ab}"].to("cuda")\n'
                    s+=f'{module}["lora_{ab}"].requires_grad_(True)\n'
                s+=f'{module}["parameters"]=[{module}["lora_A"],{module}["lora_B"]]\n'
        s+=f'params={params}\n'
        s+='opt=torch.optim.AdamW(params,0.0000002,0.0)\n'
        if shard:
            s+='opt["m"]=[checkpoint["optimizer.m."+str(i)].to("cuda") for i in range(16)]\n'
            s+='opt["v"]=[checkpoint["optimizer.v."+str(i)].to("cuda") for i in range(16)]\n'
            s+='opt["step_count"]=int(checkpoint["optimizer.step_count"].item())\n'
            s+=f'assert opt["step_count"]=={start},"RML05_SHARD_WRONG_RESUME_STEP"\n'
        s+=f'print("RML05_SHARD_BEGIN",{shard},{start},{end})\n'
        s+='running_loss=0.0\n'
        s+=f'for sample in range({start},{end}):\n'
        s+=(
            "    opt.zero_grad()\n"
            "    loss=supervised_loss(sample)\n"
            '    assert loss.is_cuda(),"RML05_SHARD_CE_OFF_GPU"\n'
            "    running_loss=running_loss+loss.item()\n"
            "    loss.backward()\n"
        )
        for module in MODULES:
            s+=f'    assert {module}["lora_B"].grad() != None, "RML05_SHARD_MISSING_LORA_GRAD_{module}"\n'
        s+=(
            "    opt.step()\n"
            "    if (sample+1)%12==0:\n"
            '        print("RML05_SHARD_PROGRESS",sample+1,round(running_loss,6),torch.cuda.memory_allocated())\n'
        )
        s+=f'assert opt["step_count"]=={end},"RML05_SHARD_OPTIMIZER_STEP_DRIFT"\n'
        s+='checkpoint={}\n'
        for module in MODULES:
            for ab in ("A","B"):
                s+=f'checkpoint["adapter.{module}.{ab}"]={module}["lora_{ab}"]\n'
        s+='for i in range(16):\n'
        s+='    checkpoint["optimizer.m."+str(i)]=opt["m"][i]\n'
        s+='    checkpoint["optimizer.v."+str(i)]=opt["v"][i]\n'
        s+='checkpoint["optimizer.step_count"]=torch.tensor([opt["step_count"]])\n'
        s+=f'assert safetensors.save_f64(checkpoint,"{state_after}"),"RML05_SAVE_F64_FAILED"\n'
        s+='adapter={}\n'
        for i in range(18,22):
            for p,module in (("Wqkv",f"qkv{i}"),("Wo",f"wo{i}")):
                for ab in ("A","B"):
                    s+=(
                        f'adapter["base_model.model.layers.{i}.attn.{p}.lora_{ab}.weight"]'
                        f'={module}["lora_{ab}"].transpose()\n'
                    )
        s+=f'assert safetensors.save(adapter,"{adapter_after}"),"RML05_SAVE_PEFT_FAILED"\n'
        s+=f'print("RML05_SHARD_DONE",{shard},opt["step_count"],round(running_loss,6),torch.cuda.memory_allocated())\n'
        name=f"shard_{shard:02}.rdy"
        (OUT/name).write_text(s,encoding="utf-8")
        manifest["shards"].append({"index":shard,"train_start":start,
            "train_end_exclusive":end,"source":name,
            "script_sha256":checksum(OUT/name),
            "state_file":state_after,
            "peft_file":adapter_after})
    with (OUT/"shard_source_lock.local.json").open("x",encoding="utf-8") as f:
        json.dump(manifest,f,indent=2)
    print(json.dumps({"shards":N//CHUNK,"rows":N,"source_sha256":manifest["source_sha256"],
        "first":manifest["shards"][0],"last":manifest["shards"][-1]},indent=2))
if __name__=="__main__":
    generate()
