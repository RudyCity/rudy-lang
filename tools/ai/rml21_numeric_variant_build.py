"""RML21 strict 256/512 FP32 numerical-method ablations.
Each candidate is separately built from F64 math reference and original
ModernBERT Rust operators; never promote a partial improvement.
"""
from pathlib import Path
import shutil,subprocess,hashlib
R=Path('G:/project/rudy-lang')
A=(R/'build/rml20-parity/f64-all/src/forward.rs').read_text()
B=(R/'build/rml17-parity/balanced/src/forward.rs').read_text()
prefix=R/'build/rml21-parity'
modifications={
 'f64-f32rope':'rope',
 'f64-f32attention':'attention',
 'f64-f32gelu':'gelu'
}
for name,thing in modifications.items():
 d=prefix/name
 if (d/'src/forward.rs').exists():raise RuntimeError('IMMUTABLE_VARIANT_EXISTS: '+name)
 d.mkdir(parents=True,exist_ok=True)
 shutil.copytree(R/'build/rml20-parity/f64-all/src',d/'src')
 for f in ('Cargo.toml','Cargo.lock'):shutil.copy2(R/'build/rml20-parity/f64-all'/f,d/f)
 s=A
 if thing=='rope':
  start=' fn rope(qkv:&mut [f32]'
  end='\n fn attention(qkv:&[f32]'
  xa=s.index(start);xb=s.index(end,xa)
  ya=B.index(start);yb=B.index(end,ya)
  s=s[:xa]+B[ya:yb]+s[xb:]
 elif thing=='attention':
  start=' fn attention(qkv:&[f32]'
  end='\n fn encoder_forward_until_f32'
  xa=s.index(start);xb=s.index(end,xa)
  ya=B.index(start);yb=B.index(end,ya)
  s=s[:xa]+B[ya:yb]+s[xb:]
 elif thing=='gelu':
  a='let gelu=(0.5*(x as f64)*(1.0+libm::erf((x as f64)*std::f64::consts::FRAC_1_SQRT_2))) as f32;'
  b='let gelu=0.5*x*(1.0+erff(x*std::f32::consts::FRAC_1_SQRT_2));'
  assert s.count(a)==1
  s=s.replace(a,b).replace('use std::slice;','use libm::erff;\nuse std::slice;')
 (d/'src/forward.rs').write_text(s)
 proc=subprocess.run(['cargo','build','--offline','--manifest-path',str(d/'Cargo.toml'),
                       '--target-dir',str(prefix/('target-'+name)),'-q'],
                       cwd=R,text=True,capture_output=True,timeout=120)
 if proc.returncode:raise RuntimeError(name+' BUILD_FAIL '+proc.stderr[-2000:])
 p=prefix/('target-'+name)/'debug/rudy_mmbert_safetensors.dll'
 print(name,hashlib.sha256((d/'src/forward.rs').read_bytes()).hexdigest(),hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
