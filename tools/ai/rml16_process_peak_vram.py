"""Independent WDDM process-attributed GPU dedicated-memory *sampled* peak."""
from pathlib import Path
import hashlib,json,os,re,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"build/rml16-vram"
OUT.mkdir(parents=True,exist_ok=True)
EXE=ROOT/"build/rml15-mmbert/rust-cargo/debug/rudy-mmbert-native-lora-train.exe"
DLL=ROOT/"build/rml15-mmbert/cuda-msvc/rudy_mmbert_sdpa_fp32.dll"
BASE=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5")
DATA=ROOT/"build/rml12-mmbert/native-train-text-432.local.jsonl"
MANIFEST=ROOT/"build/rml12-mmbert/native-train-text-432.receipt.json"
SAVE=OUT/"gpu-fp32-36step-native-checkpoint.json"
SAMP=OUT/"gpu-fp32-36step-wddm-samples.json"
EVID=OUT/"gpu-fp32-36step-vram-evidence.json"
for path in (SAVE,SAMP,EVID):
    if path.exists():raise SystemExit(f"IMMUTABLE_OUTPUT_EXISTS: {path}")
env=os.environ.copy()
env.update(RUDY_EXPERIMENTAL_MMBERT_CUDA_SDPA="1",
           RUDY_MMBERT_CUDA_DLL=str(DLL),RAYON_NUM_THREADS="4")
cmd=[str(EXE),str(BASE/"tokenizer/tokenizer.json"),str(BASE/"model.safetensors"),
     str(DATA),str(MANIFEST),str(SAVE),"36","-"]
t0=time.perf_counter()
process=subprocess.Popen(cmd,env=env,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                         text=True,errors="replace")
watcher=subprocess.Popen([
    "powershell.exe","-NoProfile","-ExecutionPolicy","Bypass","-File",
    str(ROOT/"tools/ai/rml16_wddm_process_memory.ps1"),"-TargetPid",str(process.pid),
    "-OutputPath",str(SAMP)
],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,errors="replace")
try:
    stdout,stderr=process.communicate(timeout=300)
except subprocess.TimeoutExpired:
    process.kill();stdout,stderr=process.communicate()
    raise RuntimeError(f"GPU_NATIVE_TRAIN_TIMEOUT {stderr[-1000:]}")
try:watchout,watcherr=watcher.communicate(timeout=25)
except subprocess.TimeoutExpired:
    watcher.kill();watchout,watcherr=watcher.communicate()
if not SAMP.exists():raise RuntimeError(f"WDDM_SAMPLING_NOT_CREATED: {watcherr[-1500:]}")
measure=json.loads(SAMP.read_text(encoding="utf-8-sig"))
match=re.search(r"owned_cuda_allocation_peak_bytes=(\d+) whole_gpu_delta_observed_bytes=(\d+)",stdout)
if process.returncode!=0 or not SAVE.exists() or not match:
    raise RuntimeError(f"GPU_TRAIN_FAILED code={process.returncode} stdout={stdout[-500:]} stderr={stderr[-1800:]}")
state=json.loads(SAVE.read_text())
report={
    "schema":"rudy.rml16.native-mmbert-hybrid-cuda-wddm-sampled-memory.v1",
    "model_sha256":"cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6",
    "gpu_backend_binary_sha256":hashlib.sha256(DLL.read_bytes()).hexdigest(),
    "native_trainer_binary_sha256":hashlib.sha256(EXE.read_bytes()).hexdigest(),
    "state_sha256":hashlib.sha256(SAVE.read_bytes()).hexdigest(),
    "train_steps":state["step"],
    "train_only":not state["DEV_TEST_used"],"gpu_backend_active":True,
    "cpu_optimizer_not_whole_gpu_graph":True,
    "allocator_explicit_cuda_malloc_peak_bytes":int(match.group(1)),
    "whole_gpu_free_delta_bytes_not_process_attributed":int(match.group(2)),
    "wddm_dedicated_bytes_peak_sampled":measure["sample_max_dedicated_bytes"],
    "wddm_counter_samples":measure["sample_count"],
    "wddm_valid_pid_samples":measure["samples_with_matched_instances"],
    "wddm_sampler_errors":measure["errors"],
    "wddm_sampled_peak_is_true_instantaneous_peak":False,
    "full_process_gpu_allocation_peak_certified":False,
    "runtime_seconds":round(time.perf_counter()-t0,3),
    "status":"PASS_SAMPLED_ATTRIBUTED" if measure["samples_with_matched_instances"]>0 else "INCOMPLETE_NO_WDDM_PID",
    "watcher_output":watchout.strip(),
}
with EVID.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2);f.write("\n")
print(json.dumps(report,indent=2))
sys.exit(0 if report["status"]=="PASS_SAMPLED_ATTRIBUTED" else 1)
