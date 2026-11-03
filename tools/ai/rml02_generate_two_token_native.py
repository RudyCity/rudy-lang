"""Generate explicit Rudy-native real mmBERT TWO-token attention forward.

Unlike RML02 single-token case, every one of 22 layers executes
6 distinct fused-QKV-derived attention heads, position-dependent RoPE and
bidirectional softmax in native Rudy, then full gated FFN and 11 heads.
No Python math is executed during generated Rudy inference.
This is still TWO TOKENS: local/global masking and padding not tested.
"""
from __future__ import annotations
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"tools/ai/rml02_native_two_token_22layers.rdy"
HEADS=(
 "guardian__escalation_needed","guardian__fraud_label",
 "guardian__frustration","reflex__action","reflex__approval_required",
 "reflex__domain","reflex__intent","reflex__urgency",
 "sunguard__severity","sunguard__threat","sunguard__verdict",
)

def generate():
    if OUT.exists():raise FileExistsError("RML02_2TOKEN_SCRIPT_ALREADY_CREATED")
    lines=[
        "# Real two-token mmBERT Q15 full-depth forward in NATIVE RUDY.",
        "# Uses real checkpoint QKV split weights; RoPE is an explicit matrix",
        "# multiplication in Rudy; attention softmax is F.sdpa in Rudy.",
        "# This is NOT proof of long sequence sliding-window masks, GPU",
        "# trainability or model production quality.",
        "import torch",
        "import safetensors",
        "nn = torch.nn",
        "F = torch.nn.functional",
        "d = safetensors.load('build/rudy_mmbert_lora/rml02_2token_attention.local.safetensors')",
        "h = d['trace.embeddings']",
        "gelu = nn.GELU()",
        "mse = nn.MSELoss()",
        "print('RML02_2TOK_REAL_ROPE_SDPA_BEGIN')",
    ]
    for i in range(22):
        p=f"layer{i}."
        if i>0:
            lines.extend((
                f"a_norm{i} = nn.LayerNorm(384,0.00001)",
                f'a_norm{i}["weight"] = d["{p}attnorm.weight"]',
                f"normed = a_norm{i}(h)",
            ))
        else:lines.append("normed = h")
        for head in range(6):
            lines.extend((
                f'q{head} = normed @ d["{p}q.head{head}"]',
                f'k{head} = normed @ d["{p}k.head{head}"]',
                f'v{head} = normed @ d["{p}v.head{head}"]',
                f'q{head} = (q{head}.reshape([1,128]) @ d["{p}rope.matrix"]).reshape([2,64])',
                f'k{head} = (k{head}.reshape([1,128]) @ d["{p}rope.matrix"]).reshape([2,64])',
                f'a{head} = F.scaled_dot_product_attention(q{head},k{head},v{head})',
            ))
        lines.extend((
            "joined = torch.cat(["+",".join(f"a{x}" for x in range(6))+"],1)",
            f'h = h + (joined @ d["{p}attout.weight"])',
            f'm_norm{i} = nn.LayerNorm(384,0.00001)',
            f'm_norm{i}["weight"] = d["{p}mlpnorm.weight"]',
            f"mn = m_norm{i}(h)",
            f'ip = mn @ d["{p}mlpin.weight"]',
            f'gate = mn @ d["{p}mlpgate.weight"]',
            f'h = h + ((gelu(ip)*gate) @ d["{p}mlpout.weight"])',
            f'err = mse(h,d["trace.layer{i}"]).item()',
            f'print("RML02_2TOK_LAYER_{i}_MSE",err)',
            f'assert err < 0.001, "RML02_2TOK_PARITY_LAYER_{i}"',
        ))
    lines.extend((
        'norm_final = nn.LayerNorm(384,0.00001)',
        'norm_final["weight"] = d["final.weight"]',
        'h = norm_final(h)',
        'final_err = mse(h,d["trace.final"]).item()',
        "print('RML02_2TOK_FINAL_MSE',final_err)",
        "assert final_err < 0.001,'RML02_2TOK_FINAL_ENCODER_MISMATCH'",
        # Match original masked-average pooling for two valid tokens.
        # Torch tensor API here uses mean(0) which may or may not exist.
        "pooled = torch.tensor([[0.5,0.5]]) @ h",
    ))
    for name in HEADS:
        lines.extend((
            f'pred = (pooled @ d["head.{name}.weight"]) + d["head.{name}.bias"]',
            f'error = mse(pred,d["head.{name}.oracle"]).item()',
            f'print("RML02_2TOK_HEAD_{name}_MSE",error)',
            f'assert error < 0.001, "RML02_2TOK_{name}_MISMATCH"',
        ))
    lines.append("print('RML02_NATIVE_2TOK_22LAYER_11HEAD_ROPE_SDPA_PASS')")
    OUT.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("generated",OUT,"lines",len(lines))
if __name__=="__main__":generate()
