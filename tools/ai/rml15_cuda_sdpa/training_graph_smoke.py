"""RML15 proof: native LoRA train_step invokes opt-in FP32 CUDA SDPA backward."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/"build/rml15-mmbert"
EXE=OUT/"rust-cargo/debug/rudy-mmbert-native-lora-train.exe"
DLL=OUT/"cuda-msvc/rudy_mmbert_sdpa_fp32.dll"
BASE=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5")
CORP=ROOT/"build/rml12-mmbert/native-train-text-432.local.jsonl"
LOCK=ROOT/"build/rml12-mmbert/native-train-text-432.receipt.json"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(path,enable=True,missing=False):
    if path.exists():raise RuntimeError(f'EXISTING_IMMUTABLE_OUTPUT:{path}')
    env=os.environ.copy();env["RAYON_NUM_THREADS"]="4"
    env["RUDY_EXPERIMENTAL_MMBERT_CUDA_SDPA"]="1" if enable else "0"
    if enable:env["RUDY_MMBERT_CUDA_DLL"]=str(DLL if not missing else OUT/"nonexistent.dll")
    args=[str(EXE),str(BASE/"tokenizer/tokenizer.json"),str(BASE/"model.safetensors"),
          str(CORP),str(LOCK),str(path),"1","-"]
    p=subprocess.run(args,cwd=ROOT,env=env,text=True,capture_output=True,errors="replace",timeout=180)
    return p
cpu=OUT/"cpu-step1-smoke.json";gpu=OUT/"gpu-step1-smoke.json"
cp=run(cpu,False);gp=run(gpu,True)
if cp.returncode or gp.returncode:
    raise RuntimeError(f"TRAIN_FAILED cpu={cp.returncode} {cp.stderr[-1200:]} gpu={gp.returncode} {gp.stderr[-1200:]}")
if "RML15_CUDA_FP32_HYBRID_OK" not in gp.stdout:raise RuntimeError("GPU_BACKEND_NOT_EXECUTED")
a=json.loads(cpu.read_text());b=json.loads(gpu.read_text())
assert a["step"]==b["step"]==1 and a["trainable_parameter_count"]==b["trainable_parameter_count"]==73728
diffs=[];values=[]
for ca,cb in zip(a["adapters"],b["adapters"]):
    for name in ("Wqkv","Wo"):
        for part in ("a","b"):
            x=np.array(ca[name][part],np.float64);y=np.array(cb[name][part],np.float64)
            diffs.append(np.max(np.abs(x-y)));values.extend(list(y-x))
maxabs=float(max(diffs))
lossdiff=abs(a["sum_train_ce"]-b["sum_train_ce"])
# AdamW is nonlinear around tiny initial gradients; test bounded updates
passed=maxabs<=5e-5 and lossdiff<=5e-4
negative=OUT/"gpu-missing-dll-should-not-exist.json"
np_=run(negative,True,True)
no_fallback=np_.returncode!=0 and not negative.exists() and "CUDA_DLL_LOAD_FAILED" in np_.stderr
data={"schema":"rudy.rml15.cuda-f32-integrated-native-train-step.v1",
      "native_binary_sha256":sha(EXE),"cuda_dll_sha256":sha(DLL),
      "train_only":True,"gpu_used_in_lora_graph":True,
      "whole_encoder_gpu_resident":False,"precise_process_vram_certified":False,
      "cpu_checkpoint_sha":sha(cpu),"gpu_checkpoint_sha":sha(gpu),
      "maxabs_lora_adapter_weights":maxabs,"abs_train_ce_diff":lossdiff,
      "cuda_backend_log":[x for x in gp.stdout.splitlines() if "RML15_CUDA_FP32_HYBRID_OK" in x],
      "missing_cuda_dll_fails_closed":no_fallback,
      "status":"PASS" if passed and no_fallback else "FAIL"}
report=OUT/"gpu-training-step1-evidence.json"
if report.exists():raise RuntimeError("RECEIPT_EXISTS")
report.write_text(json.dumps(data,indent=2)+"\n")
print(json.dumps(data,indent=2))
sys.exit(0 if data["status"]=="PASS" else 1)
