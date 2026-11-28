"""RML07 true 36-step Q15 full-shard softmax CUDA residency experiment.

Fork only the NATIVE Rudy training SCRIPT into an ignored build directory
with unique output file names; NEVER mutate or overwrite the original
432-step run. Restore immutable step-396 F64 AdamW state, run the 36
remaining real AI Silver TRAIN rows with the isolated CUDA-softmax Rudy
build, and require every local attention softmax output to be CUDA.

Collect process wall time, CUDA allocator samples printed by native Rudy,
and best-effort *process-specific* nvidia-smi sample (WDDM may return N/A).
Verify F64 optimizer state, PEFT adapter and parity to the original run.

No user DEV/TEST; not a model generalization study or production gate.
"""
from __future__ import annotations

import argparse,json,re,subprocess,time
from pathlib import Path
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA
from rml05_audit_full432_native import _check_full_tensor,_check_adapter

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"build/rudy_mmbert_lora/rml05_full432_native_segments"
EXE=ROOT/"build/rml07-softmax/Release/rudy.exe"
DLL=ROOT/"build/rml07-softmax/Release/rudy_cuda.dll"
SCRIPT=BASE/"shard_11.rdy"
REPLAY=ROOT/"build/rudy_mmbert_lora/rml07_fullshard11_cuda_softmax_replay.local.rdy"
OUT_STATE=BASE/"shard_11_cuda_softmax_20261103_state_f64.local.safetensors"
OUT_ADAPTER=BASE/"shard_11_cuda_softmax_20261103_adapter_f32.local.safetensors"
ORIG_STATE=BASE/"shard_11_state_f64.local.safetensors"
ORIG_ADAPTER=BASE/"shard_11_adapter_f32.local.safetensors"
REFERENCE=BASE/"shard_10_state_f64.local.safetensors"

def generate():
    if any(p.exists() for p in (REPLAY,OUT_STATE,OUT_ADAPTER)):
        raise FileExistsError("RML07_GPU_SHARD_REPLAY_ALREADY_CREATED")
    script=SCRIPT.read_text(encoding="utf-8")
    replacements={
       "shard_11_state_f64.local.safetensors":
         OUT_STATE.name,
       "shard_11_adapter_f32.local.safetensors":
         OUT_ADAPTER.name,
    }
    for before,after in replacements.items():
        if script.count(before)!=1:raise RuntimeError("RML07_SCRIPT_OUTPUT_ANCHOR")
        script=script.replace(before,after)
    old='        probs=torch.softmax((q @ k.transpose()) * 0.125,1)'
    if script.count(old)!=4:raise RuntimeError("RML07_FOUR_QKV_SOFTMAX_MISSING")
    script=script.replace(old,old+'\n'
        '        assert probs.is_cuda(), "RML07_FULLSHARD_SOFTMAX_CPU_FALLBACK"')
    REPLAY.write_text(script,encoding="utf-8")
    return checksum(REPLAY)

def gpu_process_memory(pid):
    try:
        proc=subprocess.run(
            ["nvidia-smi",
             "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader,nounits"],
             capture_output=True,text=True,timeout=5)
        if proc.returncode:return None
        for line in proc.stdout.splitlines():
            parts=[v.strip() for v in line.split(",")]
            if len(parts)>=2 and parts[0]==str(pid):
                return int(parts[1]) if parts[1].isdigit() else None
    except (OSError,subprocess.TimeoutExpired):pass
    return None

def run(out):
    out=Path(out)
    if out.exists():raise FileExistsError("RML07_SHARD_BENCHMARK_ALREADY_FROZEN")
    for p in (EXE,DLL,SCRIPT,REFERENCE,ORIG_STATE,ORIG_ADAPTER):
        if not p.is_file():raise FileNotFoundError(str(p))
    hash_=generate()
    t0=time.perf_counter()
    proc=subprocess.Popen([str(EXE),str(REPLAY)],cwd=str(ROOT),
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    vram=[]
    while proc.poll() is None:
        sample=gpu_process_memory(proc.pid)
        if sample is not None:vram.append(sample)
        if time.perf_counter()-t0>150:
            proc.kill()
            raise TimeoutError("RML07_FULLSHARD_TIMEOUT")
        time.sleep(.2)
    stdout,stderr=proc.communicate(timeout=15)
    elapsed=time.perf_counter()-t0
    if proc.returncode!=0 or "RML05_SHARD_DONE 11 432" not in stdout:
        raise RuntimeError("RML07_FULLSHARD_NATIVE_FAILURE\n"+stdout[-850:]+"\n"+stderr[-1000:])
    _check_full_tensor(OUT_STATE,432)
    _check_adapter(OUT_ADAPTER)
    progress=re.findall(r"RML05_SHARD_PROGRESS\s+(\d+)\s+([\d.eE+-]+)\s+(\d+)",stdout)
    if len(progress)!=3:raise ValueError("RML07_WRONG_PROGRESS_COUNT")
    alloc=[int(v[2]) for v in progress]
    original_adapter_hash=checksum(ORIG_ADAPTER)
    current_adapter_hash=checksum(OUT_ADAPTER)
    drift=None
    if current_adapter_hash!=original_adapter_hash:
        from safetensors.torch import load_file
        import torch
        orig=load_file(str(ORIG_ADAPTER));result=load_file(str(OUT_ADAPTER))
        drift=max(float((orig[k]-result[k]).abs().max()) for k in orig)
        if drift>1e-5:raise ValueError("RML07_GPU_SOFTMAX_SHARD_ADAPTER_PARITY_REGRESSION")
    report={
        "schema":"rudy.rml07.real36-example-native-cuda-softmax-shard-benchmark.v1",
        "parent_checkpoint_sha256":CHECKPOINT_SHA,
        "native_rudy_binary_sha256":checksum(EXE),
        "cuda_library_sha256":checksum(DLL),
        "source_script_sha256":checksum(SCRIPT),
        "replay_script_sha256":hash_,
        "source_optimizer_step":396,
        "final_optimizer_step":432,
        "real_train_examples":36,
        "train_only":True,
        "human_gold":False,
        "all_four_layer_cuda_softmax_is_cuda_assertions_passed":True,
        "source_final_adapter_sha256":original_adapter_hash,
        "cuda_final_adapter_sha256":current_adapter_hash,
        "cuda_adapter_byte_exact":current_adapter_hash==original_adapter_hash,
        "cuda_adapter_max_abs_parameter_diff_if_not_byte_exact":drift,
        "wall_clock_seconds":elapsed,
        "native_cuda_allocator_last_progress_bytes":alloc[-1],
        "native_cuda_allocator_highest_sampled_bytes":max(alloc),
        "process_specific_nvidia_smi_samples_mib":len(vram),
        "process_specific_nvidia_smi_max_sample_mib":max(vram) if vram else None,
        "not_a_gpu_kernel_timeline":True,
        "no_verified_full_rudy_tokenizer":True,
        "new_model_independent_test_accuracy":None,
        "production_approved":False,
        "release_decision":"NO_GO",
    }
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("--out",required=True)
    run(arg.parse_args().out)
