"""Derive eight-token masked native Rudy test from verified 22-layer baseline.

Same native full encoder graph/weight model. Changes sequence length, exact
rotary operator, SDPA additive key-padding mask, and masked pooling weights.
No inference/training delegated to Python.
"""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/"tools/ai/rml02_native_two_token_22layers.rdy"
TARGET=ROOT/"tools/ai/rml02_native_eight_token_masked.rdy"

def generate():
    if TARGET.exists():raise FileExistsError("RML02_MASKED_EIGHT_SCRIPT_FROZEN")
    src=SOURCE.read_text(encoding="utf-8")
    pairs=(
        ("rml02_2token_attention.local.safetensors",
         "rml02_8token_padded_attention.local.safetensors"),
        ("reshape([1,128])","reshape([1,512])"),
        ("reshape([2,64])","reshape([8,64])"),
        ("F.scaled_dot_product_attention(q",
         "F.scaled_dot_product_attention(q"), # no-op checked separately
        ("pooled = torch.tensor([[0.5,0.5]]) @ h",
         'pooled = d["trace.pooling_weights"] @ h'),
        ("RML02_2TOK","RML02_8TOK_MASKED"),
        ("RML02_NATIVE_2TOK","RML02_NATIVE_8TOK_MASKED"),
    )
    for a,b in pairs:
        if a==b:
            if src.count(a)!=132:raise RuntimeError("RML02_EXPECTED_HEADS_IN_NATIVE_CODE")
            continue
        if a not in src:raise RuntimeError("RML02_MISSING_SEQUENCE_SOURCE:"+a)
        src=src.replace(a,b)
    # Supply the exact additive mask to every one of 132 head SDPA calls.
    old="F.scaled_dot_product_attention(q{0},k{0},v{0})"
    for i in range(6):
        old=f"F.scaled_dot_product_attention(q{i},k{i},v{i})"
        new=f'F.scaled_dot_product_attention(q{i},k{i},v{i},d["trace.attention_mask"])'
        if src.count(old)!=22:raise RuntimeError("RML02_MISSING_22_HEAD_ATTENTION:"+str(i))
        src=src.replace(old,new)
    if src.count("reshape([8,64])")!=264 or src.count("trace.attention_mask")!=132:
        raise RuntimeError("RML02_8TOK_INVALID_TRACE_AND_ROPE_COUNTS")
    TARGET.write_text(src,encoding="utf-8")
    print("RML02_8TOK_NATIVE_SCRIPT_CREATED",TARGET,"bytes",len(src))
if __name__=="__main__":
    generate()
