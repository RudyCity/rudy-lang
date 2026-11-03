"""RML21 real WSL CUDA SDPA model-independent NumPy test fixtures."""
from pathlib import Path
import numpy as np
R=Path('G:/project/rudy-lang');DIR=R/'build/rml21-parity/linux-real-gpu'
DIR.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(101)
for n,layer in ((17,18),(129,19),(129,18)):
    name=f"cuda-{n}-l{layer}"
    base=DIR/name
    qkv=rng.normal(0,0.15,(n,3,6,64)).astype('float32')
    mask=np.ones(n,dtype=np.uint32);mask[-1]=0
    dout=rng.normal(0,0.1,(n,6,64)).astype('float32')
    for ext,value in [('qkv.bin',qkv),('mask.bin',mask),('dout.bin',dout)]:
        p=base.with_suffix('.'+ext)
        if p.exists():raise RuntimeError(f'IMMUTABLE_INPUT_EXISTS: {p}')
        p.write_bytes(value.tobytes())
print('RML21_FIXTURE_CASES_READY 3')
