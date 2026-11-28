"""Generate a real-Q15-label native Rudy four-layer LoRA research pilot.

Reads a verified *fixture manifest* to determine actual variable sequence
lengths; emitted Rudy program reads its safetensors input and performs
ALL 4 LoRA layer updates inside Rudy C11. No Python optimizer operations.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/"tools/ai/rml04_native_fourlayer_verdict.rdy"
OUT=ROOT/"tools/ai/rml05_native_4case_supervised_pilot.rdy"
DATA=ROOT/"build/rudy_mmbert_lora/rml05_real_q15_pilot.local.safetensors"

def generate():
    if OUT.exists():raise FileExistsError("RML05_TRAIN_SCRIPT_ALREADY_CREATED")
    lock=json.loads(DATA.with_suffix(".manifest.local.json").read_text(encoding="utf-8"))
    if (lock["schema"]!="rudy.rml05.native-four-pretrained-lora-real-train-pilot.v1"
        or lock["pilot_train_rows"]!=4 or lock["dev_rows_used"] or lock["test_rows_used"]
        or lock["trainable_lora_parameters"]!=73728):
        raise ValueError("RML05_PILOT_NOT_SEALED")
    lengths=[v["length"] for v in lock["pilot"]]
    if len(set(lengths))<2:
        raise RuntimeError("RML05_REQUIRES_VARIABLE_SEQUENCES")
    src=SOURCE.read_text(encoding="utf-8")
    replacements=[
        ("rml04_fourlayer_verdict.local.safetensors","rml05_real_q15_pilot.local.safetensors"),
        ('x=d["input.layer17"]', '# Frozen 18-layer inputs vary per supervised TRAIN example'),
        ('target=d["target.synthetic_verdict"]','# Three real Q15 AI-silver classification labels per example'),
        ('def classify():\n    h=x',
         'def classify(sample,seq_len):\n    key="case"+str(sample)+"."\n    h=d[key+"input.layer17"]'),
        ('reshape([1,128])','reshape([1,seq_len*64])'),
        ('reshape([2,64])','reshape([seq_len,64])'),
        ('torch.zeros([2,384])','torch.zeros([seq_len,384])'),
        ('d["pool"]','d[key+"pool"]'),
        ('return (pool @ d["head.verdict.weight"]) + d["head.verdict.bias"]',
         '''return [
         (pool @ d["head.verdict.weight"]) + d["head.verdict.bias"],
         (pool @ d["head.threat.weight"]) + d["head.threat.bias"],
         (pool @ d["head.severity.weight"]) + d["head.severity.bias"]
    ]'''),
    ]
    for i in range(18,22):
        replacements.append((f'd["layer{i}.rope.matrix"]','d[key+"rope.matrix"]'))
    for before,after in replacements:
        if src.count(before)<1:
            raise RuntimeError("RML05_MISSING_GRAPH_ANCHOR:"+before)
        src=src.replace(before,after)
    if "logits=classify()" not in src:
        raise RuntimeError("RML05_UNKNOWN_FOUR_LAYER_SOURCE")
    src=src[:src.index("logits=classify()")]
    src+="\n# Each of the 4 TRAIN samples has a different actual tokenizer sequence length.\n"
    src+=f"lengths={lengths!r}\n"
    src+=('ce=nn.CrossEntropyLoss()\n'
          'def supervised_loss(sample):\n'
          '    key="case"+str(sample)+"."\n'
          '    logits=classify(sample,lengths[sample])\n'
          '    return ce(logits[0],d[key+"label.verdict"]) + ce(logits[1],d[key+"label.threat"]) + ce(logits[2],d[key+"label.severity"])\n'
          'initial_total=0.0\n'
          'for sample in range(4):\n'
          '    before_logits=classify(sample,lengths[sample])\n'
          '    key="case"+str(sample)+"."\n'
          '    baseline=mse(before_logits[0],d[key+"reference.verdict"]).item()\n'
          '    print("RML05_ORIGINAL_Q15_VERDICT_PARITY_MSE",sample,baseline)\n'
          '    assert baseline < 0.001, "Original Q15 pretrained per-case parity failed"\n'
          '    initial_total=initial_total+supervised_loss(sample).item()\n'
          'print("RML05_PILOT_INITIAL_SUPERVISED_CE",initial_total)\n'
          'params=')
    params=" + ".join(f'qkv{i}["parameters"] + wo{i}["parameters"]'
                    for i in range(18,22))
    src+=params+"\n"
    src+=('opt=torch.optim.AdamW(params,0.0000002,0.0)\n'
          'for sample in range(4):\n'
          '    opt.zero_grad()\n'
          '    value=supervised_loss(sample)\n'
          '    print("RML05_TRAIN_CE_BEFORE_UPDATE",sample,value.item(),lengths[sample])\n'
          '    value.backward()\n')
    for i in range(18,22):
        src+=f'    assert qkv{i}["lora_B"].grad() != None, "Q15 train Wqkv grad missing layer{i}"\n'
        src+=f'    assert wo{i}["lora_B"].grad() != None, "Q15 train Wo grad missing layer{i}"\n'
    src+=('    opt.step()\n'
          'final_total=0.0\n'
          'for sample in range(4):\n'
          '    final_total=final_total+supervised_loss(sample).item()\n'
          'print("RML05_PILOT_FINAL_SUPERVISED_CE",final_total)\n'
          'assert final_total < initial_total, "Rudy four-case actual Q15 TRAIN labels did not improve"\n')
    for i in range(18,22):
        src+=f'assert mse(qkv{i}["weight"],d["layer{i}.base.qkv"]).item() == 0.0, "Original QKV layer{i} changed"\n'
        src+=f'assert mse(wo{i}["weight"],d["layer{i}.base.wo"]).item() == 0.0, "Original Wo layer{i} changed"\n'
    src+="adapter={}\n"
    for i in range(18,22):
        for projection,variable in (("Wqkv",f"qkv{i}"),("Wo",f"wo{i}")):
            for ab in ("A","B"):
                src+=f'adapter["base_model.model.layers.{i}.attn.{projection}.lora_{ab}.weight"]={variable}["lora_{ab}"].transpose()\n'
    src+=(
        "safetensors.save(adapter,'build/rudy_mmbert_lora/rml05_q15_real_supervised_pilot.local.safetensors')\n"
        "print('RML05_NATIVE_Q15_REAL_LABELS_FOUR_EXAMPLES_PASS')\n"
    )
    if src.count('d[key+"rope.matrix"]')!=8:
        raise RuntimeError("RML05_ALL_EIGHT_REAL_QK_ROPE_BRANCHES_REQUIRED")
    OUT.write_text(src,encoding="utf-8")
    print("RML05_GENERATED",OUT,"bytes",len(src),"lengths",lengths)
if __name__=="__main__":
    generate()
