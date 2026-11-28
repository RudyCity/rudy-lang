"""Create self-contained ignored Rust source copies for numerical parity experiments."""
from pathlib import Path
import shutil,sys
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/"src/ai/native/mmbert_safetensors"
ROOT_OUT=ROOT/"build/rml16-parity"
pattern="""            let mut acc=0f32;
            for i in 0..input {acc+=xr[i]*wr[i];}
            dest[o]=acc;"""
def patch_fma(lanes:int):
    sums="\n".join([f"            let mut a{i}=0f32;" for i in range(lanes)])
    steps="\n".join([f"                    {i}=>a{i}=xr[idx].mul_add(wr[idx],a{i})," for i in range(lanes)])
    expr=" + ".join(f"a{i}" for i in range(lanes))
    return f"""            {sums.lstrip()}
            for idx in 0..input {{
                match idx % {lanes} {{
{steps}
                    _=>unreachable!(),
                }}
            }}
            dest[o]={expr};"""
def patch_f64():
    return """            let mut acc=0f64;
            for i in 0..input {acc+=(xr[i] as f64)*(wr[i] as f64);}
            dest[o]=acc as f32;"""
variants={"fma4":patch_fma(4),"fma8":patch_fma(8),"f64linear":patch_f64()}
for name,replacement in variants.items():
    dst=ROOT_OUT/name
    if dst.exists():raise FileExistsError(f"IMMUTABLE_VARIANT_DIR_EXISTS {dst}")
    shutil.copytree(SOURCE,dst,ignore=shutil.ignore_patterns("target"))
    path=dst/"src/forward.rs"
    orig=path.read_text(encoding="utf-8")
    if orig.count(pattern)!=1:raise ValueError("SOURCE_MATH_CHANGED")
    path.write_text(orig.replace(pattern,replacement),encoding="utf-8")
    print(name,len(path.read_bytes()),path)
