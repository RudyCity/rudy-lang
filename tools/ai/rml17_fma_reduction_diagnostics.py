"""RML17 isolated FMA8 reduction-order diagnostics; no tracked source modifications."""
from pathlib import Path
import subprocess, json, hashlib, os, sys, shutil, time
ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/'build/rml17-parity'
BASE=ROOT/'build/rml16-parity/fma8norm64'
ITEMS={
 'balanced':"dest[o]=((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7));",
 'half64':"dest[o]=([a0,a1,a2,a3,a4,a5,a6,a7].iter().map(|&v|v as f64).sum::<f64>()) as f32;",
 'interleave':"dest[o]=(((a0+a4)+(a1+a5))+((a2+a6)+(a3+a7)));",
 'fma_4pairs':"dest[o]=((a0+a2)+(a4+a6))+((a1+a3)+(a5+a7));",
}
ORIGINAL="dest[o]=a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;"
report=[]
for name,replace in ITEMS.items():
    variant=DIR/name
    variant.mkdir(parents=True,exist_ok=True)
    if not (variant/'src/forward.rs').exists():
        shutil.copytree(BASE/'src',variant/'src',dirs_exist_ok=True)
        shutil.copy2(BASE/'Cargo.toml',variant/'Cargo.toml')
        shutil.copy2(BASE/'Cargo.lock',variant/'Cargo.lock')
        src=(variant/'src/forward.rs').read_text()
        if src.count(ORIGINAL)!=1:raise ValueError('origin reduction missing')
        (variant/'src/forward.rs').write_text(src.replace(ORIGINAL,replace))
    src_sha=hashlib.sha256((variant/'src/forward.rs').read_bytes()).hexdigest()
    target=DIR/('target-'+name)
    start=time.time()
    build=subprocess.run(['cargo','build','--offline','--manifest-path',str(variant/'Cargo.toml'),'--target-dir',str(target),'-q'],cwd=ROOT,text=True,capture_output=True,timeout=180)
    if build.returncode:
        report.append(dict(candidate=name,build='FAIL',stderr=build.stderr[-1000:]));continue
    dll=target/'debug/rudy_mmbert_safetensors.dll'
    receipt=DIR/(name+'-256.json')
    if not receipt.exists():
        run=subprocess.run([sys.executable,str(ROOT/'tools/ai/rml12_mmbert_full_forward_parity.py'),
                           '--lengths','256','--dll',str(dll),'--out',str(receipt)],
                           cwd=ROOT,text=True,capture_output=True,errors='replace',timeout=210,
                           env=dict(os.environ,OMP_NUM_THREADS='4'))
    else:run=None
    if not receipt.exists():
        report.append(dict(candidate=name,build='PASS',oracle='ERROR',error=run.stderr[-1000:] if run else '?'));continue
    data=json.loads(receipt.read_text())
    row=data['results'][0]
    v=dict(candidate=name,source_sha256=src_sha,dll_sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),
           error256=row['maxabs_final'],pass256=row['pass'],head_error=row['maxabs_head'],
           frame12_error=row['maxabs_layer'][11],seconds=round(time.time()-start,2))
    report.append(v)
    print(json.dumps(v),flush=True)
out=DIR/'rml17-reduction-order-results.json'
if out.exists():raise RuntimeError('IMMUTABLE_OUTPUT_EXISTS')
out.write_text(json.dumps({'threshold':1e-3,'main_runtime_source_modified':False,'results':report},indent=2)+'\n')
print('RML17_RESULTS',str(out))
