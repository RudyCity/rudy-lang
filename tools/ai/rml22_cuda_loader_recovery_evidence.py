"""RML22 reproducible post-fix Linux/Windows same-process loader recovery.
Linux runs non-CUDA ABI shim; Windows uses real CUDA DLL, no model needed.
"""
from pathlib import Path
import hashlib,json,os,subprocess,time
R=Path('G:/project/rudy-lang')
OUT=R/'build/rml22-parity/cuda-loader-recovery-cross-platform-evidence.json'
if OUT.exists():raise RuntimeError('IMMUTABLE_EVIDENCE_EXISTS')
WIN_DLL=R/'build/rml15-mmbert/cuda-msvc/rudy_mmbert_sdpa_fp32.dll'
WIN_TEST=R/'build/rml22-parity/rudy_windows_cuda_loader_smoke.exe'
LINUX_BIN='/tmp/rml19-linux-cuda-ffi/rudy_linux_ffi_smoke'
LINUX_SHIM='/tmp/rml19-linux-cuda-ffi/librudy_cuda_shim.so'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def execute(cmd,env=None):
 t=time.monotonic()
 result=subprocess.run(cmd,cwd=R,capture_output=True,text=True,encoding='utf-8',
                       errors='replace',env=env,timeout=90)
 return {'exit_code':result.returncode,'stdout':result.stdout.strip(),
         'stderr_tail':result.stderr[-1000:],'duration_s':round(time.monotonic()-t,3)}
linux=execute(['wsl.exe','-d','Ubuntu','-e','env',
               'RUDY_MMBERT_CUDA_DLL='+LINUX_SHIM,LINUX_BIN,'recover'])
wenv=os.environ.copy()
wenv['RUDY_MMBERT_CUDA_DLL']=str(WIN_DLL)
windows=execute([str(WIN_TEST),'windows-recover'],env=wenv)
if linux['exit_code']!=0 or 'RML22_LINUX_MISSING_THEN_RECOVER_SAME_PROCESS_PASS' not in linux['stdout']:
 raise RuntimeError('LINUX_LOADER_RETRY_FAILED '+str(linux))
if windows['exit_code']!=0 or 'RML22_WINDOWS_MISSING_THEN_RECOVER_SAME_PROCESS_PASS' not in windows['stdout']:
 raise RuntimeError('WINDOWS_LOADER_RETRY_FAILED '+str(windows))
result={'schema':'rudy.rml22.same-process-cuda-loader-recovery.v1',
        'linux_simulated_abi_not_cuda':True,
        'windows_actual_cuda_library':True,
        'linux_missing_then_retry':linux,'windows_missing_then_retry':windows,
        'windows_cuda_dll_sha256':sha(WIN_DLL),
        'windows_rust_test_binary_sha256':sha(WIN_TEST),
        'rust_loader_source_sha256':sha(R/'src/ai/native/mmbert_lora_train/src/cuda_sdpa.rs'),
        'linux_shim_binary_cert_sha_path':str(R/'build/rml19-parity/linux-ffi-shim-sha256.txt'),
        'same_process_recovery_verified_both_platforms':True,
        'real_linux_gpu_kernel_tested':False,
        'model_production_approved':False}
with OUT.open('x',encoding='utf8') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps({'linux_status':linux['exit_code'],
 'windows_status':windows['exit_code'],
 'windows_real_cuda_dll':sha(WIN_DLL)[:16],
 'both_recovered':result['same_process_recovery_verified_both_platforms']},indent=2))
