"""Rudy RML07 measured four-case Q15 native CPU-vs-CUDA microbenchmark.

This measures ACTUAL Rudy executable, repeated and warmed, identical
4 frozen AI-Silver TRAIN examples, 12–28 tokens, four last-layer LoRA,
3 SunGuard heads, five? optimizer updates: one per example.

NOT production throughput / 432-row timing / independent model quality.
"""
from __future__ import annotations
import argparse
import json
import re
import statistics
import subprocess
import time
from pathlib import Path
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA

ROOT=Path(__file__).resolve().parents[2]
RUDY=ROOT/"build/Release/rudy.exe"
CPU=ROOT/"tools/ai/rml05_native_4case_supervised_pilot.rdy"
GPU=ROOT/"tools/ai/rml07_native_fourlayer_cuda_pilot.rdy"
ADAPTER_CPU=ROOT/"build/rudy_mmbert_lora/rml05_q15_real_supervised_pilot.local.safetensors"
ADAPTER_GPU=ROOT/"build/rudy_mmbert_lora/rml07_q15_cuda_supervised_pilot.local.safetensors"

def run(script):
    started=time.perf_counter()
    r=subprocess.run([str(RUDY),str(script)],cwd=str(ROOT),
          capture_output=True,text=True,timeout=150)
    elapsed=time.perf_counter()-started
    if r.returncode!=0:
        raise RuntimeError(f"RML07_EXEC_FAILED:{script}\n{r.stderr[-2000:]}")
    found=re.findall(r"RML05_PILOT_FINAL_SUPERVISED_CE\s+([0-9.eE+-]+)",r.stdout)
    if len(found)!=1:raise ValueError("RML07_MISSING_LOSS")
    memory=re.findall(r"RML07_MEMORY_AFTER_TRAIN\s+(\d+)",r.stdout)
    return {"wall_s":elapsed,"final_train_ce":float(found[0]),
            "end_cuda_allocated_bytes":int(memory[0]) if memory else None,
            "complete":True}

def benchmark(out,repeats):
    out=Path(out)
    if out.exists():raise FileExistsError("RML07_BENCHMARK_ALREADY_SEALED")
    if repeats not in (2,3,5):raise ValueError("RML07_REPEAT_COUNT_INVALID")
    for p in (RUDY,CPU,GPU,ADAPTER_CPU,ADAPTER_GPU):
        if not p.is_file():raise FileNotFoundError(p)
    samples={}
    for kind,script in (("CPU",CPU),("CUDA",GPU)):
        warm=run(script)
        values=[run(script) for _ in range(repeats)]
        samples[kind]={"warmup":warm,
            "runs":values,
            "median_wall_s":statistics.median(q["wall_s"] for q in values),
            "min_wall_s":min(q["wall_s"] for q in values),
            "max_wall_s":max(q["wall_s"] for q in values)}
    expected=checksum(ADAPTER_CPU)
    if checksum(ADAPTER_GPU)!=expected:
        raise RuntimeError("RML07_DIFFERENT_CUDA_CPU_WEIGHT_CHECKSUM")
    if abs(samples["CPU"]["runs"][-1]["final_train_ce"]-
           samples["CUDA"]["runs"][-1]["final_train_ce"])>1e-8:
        raise RuntimeError("RML07_LOSS_DRIFT")
    info={
        "schema":"rudy.rml07.measured-four-case-native-lora-pilot.v1",
        "real_original_q15_sha256":CHECKPOINT_SHA,
        "dataset_size_total_train":432,
        "benchmark_rows":4,
        "sequence_lengths":[15,12,28,28],
        "trainable_lora_params":73728,
        "optimizer_steps_per_run":4,
        "gpu":"RTX 3070 Ti Laptop 8GB",
        "rudy_executable":str(RUDY),
        "rudy_binary_sha256":checksum(RUDY),
        "cpu_gpu_identical_adapter_sha256":expected,
        "cpu_median_wall_s":samples["CPU"]["median_wall_s"],
        "cuda_median_wall_s":samples["CUDA"]["median_wall_s"],
        "speedup_cpu_over_cuda_median":(
           samples["CPU"]["median_wall_s"]/samples["CUDA"]["median_wall_s"]),
        "reported_gpu_memory_is_end_allocated_NOT_PEAK":True,
        "not_full_model_or_long_sequence_benchmark":True,
        "not_independent_model_quality_evaluation":True,
        "production_approved":False,
        "samples":samples,
    }
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f:json.dump(info,f,indent=2)
    print(json.dumps({k:v for k,v in info.items() if k not in ("samples",)},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True)
    p.add_argument("--repeats",type=int,default=3)
    a=p.parse_args()
    benchmark(a.out,a.repeats)
