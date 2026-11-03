"""RML19 non-shipping dynamic layer trace build. Original source remains untouched."""
from pathlib import Path
import shutil,subprocess,hashlib
R=Path('G:/project/rudy-lang'); old=R/'build/rml17-parity/node-debug'
out=R/'build/rml19-parity/dynamic-layer-debug'
out.mkdir(parents=True,exist_ok=True)
if not (out/'src/forward.rs').exists():
    shutil.copytree(old/'src',out/'src',dirs_exist_ok=True)
    for n in ['Cargo.toml','Cargo.lock']:shutil.copy2(old/n,out/n)
    p=out/'src/forward.rs'
    s=p.read_text()
    s=s.replace('if layer==11','if layer==diag_layer')
    needle='    for layer in 0..until{\n'
    assert s.count(needle)==1
    s=s.replace(needle,'''    // Diagnostic-only env override. Not part of production Rust package.
    let diag_layer=std::env::var("RUDY_DIAG_LAYER").ok()
       .and_then(|s|s.parse::<usize>().ok()).unwrap_or(11);
'''+needle)
    p.write_text(s)
p=out/'src/forward.rs'
build=subprocess.run(['cargo','build','--offline','--manifest-path',str(out/'Cargo.toml'),'--target-dir',str(R/'build/rml19-parity/target-debug'),'-q'],
    cwd=R,text=True,capture_output=True,timeout=120)
if build.returncode:raise RuntimeError(build.stderr[-3000:])
dll=R/'build/rml19-parity/target-debug/debug/rudy_mmbert_safetensors.dll'
print('RML19_DLL',str(dll),hashlib.sha256(dll.read_bytes()).hexdigest())
