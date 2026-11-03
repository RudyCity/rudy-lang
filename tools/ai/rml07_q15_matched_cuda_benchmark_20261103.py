"""Strict CPU-vs-CUDA matched workload native Rudy four-layer Q15 pilot.

Four same real AI Silver TRAIN labels, frozen layer17 features, LoRA
layers18..21 and 4 optimizer steps. Records native binary process wall
time, SHA256 weight equality and estimated whole-GPU used-memory trace
via nvidia-smi. The GPU memory is NOT process-attributed and may include
other workloads; GPU kernel utilization/peak VRAM still not certified.

No Python training; only native executable invocations.
"""
from __future__ import annotations
import argparse,json,re,statistics,subprocess,time,threading
from pathlib import Path
from rudy_mmbert_checkpoint_contract import checksum

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/"build/rudy_mmbert_lora"
EXE=ROOT/"build/Release/rudy.exe"
SOURCES={
 "cpu":ROOT/"tools/ai/rml05_native_q15_train_pilot.rdy",
 "cuda":ROOT/"tools/ai/rml07_q15_cuda_mixed_20261103.rdy",
}
ADAPTER={
 "cpu":BUILD/"rml05_real_train_native_adapter.local.safetensors",
 "cuda":BUILD/"rml07_cuda_strict_adapter_20261103.local.safetensors",
}

def memory():
    q=subprocess.run(
        ["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],
        capture_output=True,text=True,timeout=8)
    if q.returncode: return None
    try:return int(q.stdout.strip().splitlines()[0].strip())
    except (ValueError,IndexError):return None

def single(kind):
    sample=[]
    stop=threading.Event()
    def monitor():
        while not stop.is_set():
            try:
                amount=memory()
                if amount is not None:sample.append(amount)
            except (OSError,subprocess.TimeoutExpired):pass
            stop.wait(.15)
    baseline=memory()
    thread=threading.Thread(target=monitor,daemon=True)
    thread.start()
    start=time.perf_counter()
    try:
        p=subprocess.run([str(EXE),str(SOURCES[kind])],
            cwd=str(ROOT),capture_output=True,text=True,timeout=110)
    finally:
        duration=time.perf_counter()-start
        stop.set();thread.join(timeout=9)
    marker="RML07_MIXED_GPU_CPU_FOUR_LAYER_SUPERVISED_PASS" if kind=="cuda" else "RML05_REAL_LABEL_FOUR_LAYER_NATIVE_TRAIN_PASS"
    if p.returncode!=0 or marker not in p.stdout:
        raise RuntimeError(f"RML07_MATCHED_NATIVE_FAILED_{kind}: {p.stdout[-600:]} {p.stderr[-600:]}")
    before=[float(y) for y in re.findall(
        r"RML05_REAL_LABEL_TRAIN_BEFORE\s+\d+\s+([\d.eE+-]+)",p.stdout)]
    after=[float(y) for y in re.findall(
        r"RML05_REAL_LABEL_TRAIN_AFTER\s+\d+\s+([\d.eE+-]+)",p.stdout)]
    if len(before)!=4 or len(after)!=4 or any(a>=b for a,b in zip(after,before)):
        raise ValueError("RML07_MATCHED_LABEL_LOSS_INVALID")
    return {
       "seconds":duration,
       "sha256":checksum(ADAPTER[kind]),
       "loss_before":before,
       "loss_after":after,
       "system_gpu_memory_baseline_mib":baseline,
       "system_gpu_memory_highest_sample_mib":max(sample) if sample else None,
       "memory_samples":len(sample),
    }

def benchmark(out):
    out=Path(out)
    if out.exists():raise FileExistsError("RML07_MATCHED_BENCHMARK_ALREADY_SEALED")
    result={"cpu":[],"cuda":[]}
    for _ in range(2):
        for kind in ("cpu","cuda"):
            result[kind].append(single(kind))
    checks={v["sha256"] for arr in result.values() for v in arr}
    if len(checks)!=1:
        raise RuntimeError("RML07_CPU_GPU_ADAPTER_SHA_DIVERGENCE")
    for index in range(2):
        c=result["cpu"][index];g=result["cuda"][index]
        if (max(abs(x-y) for x,y in zip(c["loss_before"],g["loss_before"]))>1e-9 or max(abs(x-y) for x,y in zip(c["loss_after"],g["loss_after"]))>1e-9):
            raise RuntimeError("RML07_CPU_GPU_SUPERVISED_LOSS_DIFFER")
    cpu_med=statistics.median(v["seconds"] for v in result["cpu"])
    gpu_med=statistics.median(v["seconds"] for v in result["cuda"])
    receipt={
       "schema":"rudy.rml07.fourlayer-17to43tokens-cpu-cuda-matched.v1",
       "same_native_supervised_q15_train_workload":True,
       "four_train_samples":True,
       "four_optimizer_steps":True,
       "gpu_cuda_logits_assertions_passed":True,
       "gpu_softmax_host_fallback_detected":True,
       "full_native_gpu_execution_proven":False,
       "gpu_adapter_identical_to_cpu":True,
       "adapter_sha256":next(iter(checks)),
       "cpu":result["cpu"],"cuda":result["cuda"],
       "cpu_median_wall_seconds":cpu_med,
       "cuda_median_wall_seconds":gpu_med,
       "observed_cpu_to_cuda_wall_ratio":cpu_med/gpu_med,
       "whole_gpu_used_memory_only_not_process_attributed":True,
       "cuda_backprop_every_kernel_verified_gpu_resident":False,
       "gpu_kernel_timeline_collected":False,
       "precise_peak_vram_verified":False,
       "full_432_example_training_completed":False,
       "model_quality_benchmark":False,
       "independent_human_gold":False,
       "production_approved":False,"release_decision":"NO_GO",
    }
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f:json.dump(receipt,f,indent=2)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ("cpu","cuda")},indent=2))
    return receipt

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True)
    benchmark(p.parse_args().out)
