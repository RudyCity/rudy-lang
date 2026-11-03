"""RML17 controlled CUDA kernel failure + transactional checkpoint recovery.
Test-only CUDA DLL; no genuine driver OOM claimed.
"""
from pathlib import Path
import hashlib,os,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'build/rml17-fault'
OUT.mkdir(parents=True,exist_ok=True)
BASE=Path('G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5')
EXE=ROOT/'build/rml15-mmbert/rust-cargo/debug/rudy-mmbert-native-lora-train.exe'
DLL=ROOT/'build/rml17-parity/cuda-fault/rudy_mmbert_sdpa_fp32.dll'
DATA=ROOT/'build/rml12-mmbert/native-train-text-432.local.jsonl'
MANIFEST=ROOT/'build/rml12-mmbert/native-train-text-432.receipt.json'
PARENT=ROOT/'build/rml15-mmbert/gpu-step1-smoke.json'
FAIL=OUT/'failed-step2-must-not-exist.json'
RETRY=OUT/'step2-after-controlled-failure.json'
RETRY2=OUT/'step2-independent-repeat.json'
REPORT=OUT/'rml17-cuda-fault-atomic-recovery.json'
for path in (FAIL,RETRY,RETRY2,REPORT):
    if path.exists():raise RuntimeError(f"EXPECTED_UNWRITTEN_OUTPUT_ALREADY_EXISTS: {path}")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
before=sha(PARENT)
def execute(path,fail=False):
    env=os.environ.copy()
    env.update(RUDY_EXPERIMENTAL_MMBERT_CUDA_SDPA='1',
               RUDY_MMBERT_CUDA_DLL=str(DLL),RAYON_NUM_THREADS='4')
    if fail:env['RUDY_MMBERT_TEST_FAIL_AT_KERNEL_CALL']='7'
    cmd=[str(EXE),str(BASE/'tokenizer/tokenizer.json'),str(BASE/'model.safetensors'),
         str(DATA),str(MANIFEST),str(path),'1',str(PARENT)]
    return subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True,errors='replace',timeout=180)
start=time.monotonic()
bad=execute(FAIL,True)
no_partial=(bad.returncode!=0 and
            'RML15_CUDA_BACKWARD_ERROR_-7' in bad.stderr and
            not FAIL.exists() and not FAIL.with_suffix('.pending').exists())
unchanged=(before==sha(PARENT))
if not no_partial or not unchanged:
    raise RuntimeError(f"FAULT_REJECTION_FAILED code={bad.returncode} err={bad.stderr[-2000:]} no_partial={no_partial} parent={unchanged}")
first=execute(RETRY)
if first.returncode!=0 or not RETRY.exists():
    raise RuntimeError(f"RECOVERY_FAILED {first.returncode} {first.stderr[-1800:]}")
second=execute(RETRY2)
if second.returncode!=0 or not RETRY2.exists():
    raise RuntimeError(f"REPEAT_FAILED {second.returncode} {second.stderr[-1800:]}")
a=json.loads(RETRY.read_text());b=json.loads(RETRY2.read_text())
if a['step']!=2 or b['step']!=2:
    raise RuntimeError("BAD_TRAINING_STEP")
report={
  "schema":"rudy.rml17.cuda-fp32-controlled-failure-atomic-state.v1",
  "train_data":"TRAIN_only",
  "failure_type":"test_only_kernel-call-preallocation-rejection_not_driver_oom",
  "failure_at_cuda_kernel_call":7,
  "failure_exit_code":bad.returncode,
  "failed_step_did_not_publish_checkpoint":no_partial,
  "parent_resume_sha_unchanged":unchanged,
  "retry_success":True,
  "retry_checkpoint_sha":sha(RETRY),
  "repeat_checkpoint_sha":sha(RETRY2),
  "retry_repeat_exact":sha(RETRY)==sha(RETRY2),
  "retry_repeat_loss_abs_diff":abs(a['sum_train_ce']-b['sum_train_ce']),
  "step":2,
  "fault_dll_sha256":sha(DLL),
  "trainer_binary_sha256":sha(EXE),
  "duration_seconds":round(time.monotonic()-start,3),
  "full_gpu_optimizer_atomicity_proven":False,
  "real_cuda_driver_oom_proven":False,
  "status":"PASS_CONTROLLED_FAILURE_AND_RESUME"
}
with REPORT.open('x',encoding='utf8') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps(report,indent=2))
