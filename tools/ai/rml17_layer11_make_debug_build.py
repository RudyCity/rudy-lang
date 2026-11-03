"""Create *ignored* diagnostic Rust cdylib exposing layer11 intermediates in trace slots 0-8.
Only for numerics investigation; not an inference API and never shipped.
"""
from pathlib import Path
import shutil,subprocess,hashlib
ROOT=Path(__file__).resolve().parents[2]
base=ROOT/'build/rml17-parity/balanced'
v=ROOT/'build/rml17-parity/node-debug'
v.mkdir(parents=True,exist_ok=True)
for file in ('Cargo.toml','Cargo.lock'):
    if not (v/file).exists():shutil.copy2(base/file,v/file)
if not (v/'src/forward.rs').exists():
    shutil.copytree(base/'src',v/'src',dirs_exist_ok=True)
    p=v/'src/forward.rs'
    s=p.read_text()
    substitutions=[
        ('    trace.extend_from_slice(&hidden); // frame 0: embeddings',
         '    trace.extend_from_slice(&hidden); // frame 0: embeddings\n    let mut diag:Vec<Vec<f32>>=Vec::new();'),
        ('        let wqkv=self.weights(&format!("{p}attn.Wqkv.weight"),&[3*H,H])?;',
         '        if layer==11 {diag.push(attn_in.clone());}\n        let wqkv=self.weights(&format!("{p}attn.Wqkv.weight"),&[3*H,H])?;'),
        ('        Self::rope(&mut qkv,n);',
         '''        if layer==11 {
            for kind in 0..3{
                let mut slice=vec![0f32;n*H];
                for row in 0..n {
                    slice[row*H..(row+1)*H].copy_from_slice(
                      &qkv[row*3*H+kind*H..row*3*H+(kind+1)*H]);
                }
                diag.push(slice);
            }
        }
        Self::rope(&mut qkv,n);'''),
        ('        let attn_out=Self::attention(&qkv,mask,n,layer%3==0);',
         '        let attn_out=Self::attention(&qkv,mask,n,layer%3==0);\n        if layer==11 {diag.push(attn_out.clone());}'),
        ('        let proj=Self::linear(&attn_out,wo,H,H)?;',
         '        let proj=Self::linear(&attn_out,wo,H,H)?;\n        if layer==11 {diag.push(proj.clone());}'),
        ('        for (a,b) in hidden.iter_mut().zip(proj){*a+=b;}',
         '        for (a,b) in hidden.iter_mut().zip(proj){*a+=b;}\n        if layer==11 {diag.push(hidden.clone());}'),
        ('        let mlp_in=Self::norm(&hidden,nm)?;',
         '        let mlp_in=Self::norm(&hidden,nm)?;\n        if layer==11 {diag.push(mlp_in.clone());}'),
        ('        let mlpout=Self::linear(&mlp,mlpw,FF,H)?;',
         '        let mlpout=Self::linear(&mlp,mlpw,FF,H)?;\n        if layer==11 {diag.push(mlpout.clone());}'),
        ('    Ok((hidden,trace))',
         '''    if until==22 && diag.len()==9 {
        for (slot,tensor) in diag.iter().enumerate() {
            trace[slot*n*H..(slot+1)*n*H].copy_from_slice(tensor);
        }
    }
    Ok((hidden,trace))''')
    ]
    for original,replacement in substitutions:
        count=s.count(original)
        if count!=1:raise RuntimeError(f'ambiguous node-debug substitution {count}: {original[:80]}')
        s=s.replace(original,replacement)
    p.write_text(s)
target=ROOT/'build/rml17-parity/target-node-debug'
proc=subprocess.run(['cargo','build','--offline','--manifest-path',str(v/'Cargo.toml'),'--target-dir',str(target),'-q'],
                    cwd=ROOT,capture_output=True,text=True,timeout=180)
if proc.returncode:raise RuntimeError(proc.stderr[-2400:])
dll=target/'debug/rudy_mmbert_safetensors.dll'
print('RML17_NODE_DEBUG_BUILT',dll,hashlib.sha256(dll.read_bytes()).hexdigest())
