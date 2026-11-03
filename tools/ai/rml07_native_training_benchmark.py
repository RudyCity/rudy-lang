"""End-to-end native Rudy PROCESS microbenchmark / reproducibility receipts.

Runs native Rudy binary directly; NEVER trains via Python. Tests:
(1) 4 real Q15 TRAIN example cross-entropy updates last4 layers, twice
(2) CUDA Q15-shaped single-projection LoRA proof three times.
Reports wall-clock process timing, NOT end-to-end GPU throughput / peak VRAM.
"""
from __future__ import annotations
import argparse
import json
import re
import statistics
import subprocess
import time
from pathlib import Path
from rudy_mmbert_checkpoint_contract import checksum

ROOT=Path(__file__).resolve().parents[2]
BINARY=ROOT/"build/Release/rudy.exe"
TRAIN=ROOT/"tools/ai/rml05_native_q15_train_pilot.rdy"
CUDA=ROOT/"tools/ai/rml07_q15_lora_cuda_probe.rdy"
ADAPTER=ROOT/"build/rudy_mmbert_lora/rml05_real_train_native_adapter.local.safetensors"

def run(source):
    start=time.perf_counter()
    proc=subprocess.run([str(BINARY),str(source)],cwd=str(ROOT),
                        capture_output=True,text=True,timeout=165)
    elapsed=time.perf_counter()-start
    if proc.returncode:
        raise RuntimeError(f"NATIVE_RUDY_FAILED_{proc.returncode}: {proc.stdout[-600:]} {proc.stderr[-600:]}")
    return elapsed,proc.stdout

def benchmark(out):
    out=Path(out)
    if out.exists():raise FileExistsError("RML05_NATIVE_BENCHMARK_IMMUTABLE")
    if not (BINARY.exists() and TRAIN.exists() and CUDA.exists()):
        raise FileNotFoundError("RML05_MISSING_NATIVE_BINARY_OR_SCRIPT")
    train=[]
    for i in range(2):
        elapsed,log=run(TRAIN)
        if "RML05_REAL_LABEL_FOUR_LAYER_NATIVE_TRAIN_PASS" not in log:
            raise ValueError("RML05_TRAIN_NATIVE_MARKER_MISSING")
        before=[(int(i),float(v)) for i,v in re.findall(
           r"RML05_REAL_LABEL_TRAIN_BEFORE\s+(\d+)\s+([\d.eE+-]+)",log)]
        after=[(int(i),float(v)) for i,v in re.findall(
           r"RML05_REAL_LABEL_TRAIN_AFTER\s+(\d+)\s+([\d.eE+-]+)",log)]
        if len(before)!=4 or len(after)!=4:
            raise ValueError("RML05_NOT_FOUR_SUPERVISED_EXAMPLES")
        if [j for j,_ in before]!=list(range(4)) or [j for j,_ in after]!=list(range(4)):
            raise ValueError("RML05_EXAMPLE_ORDER_MISMATCH")
        if any(after[j][1]>=before[j][1] for j in range(4)):
            raise ValueError("RML05_TRUE_TRAIN_LABEL_LOSS_FAILED_TO_DECREASE")
        train.append({"wall_seconds":elapsed,
                      "loss_before":[v for _,v in before],
                      "loss_after":[v for _,v in after],
                      "adapter_sha256":checksum(ADAPTER)})
    if train[0]["adapter_sha256"]!=train[1]["adapter_sha256"]:
        raise ValueError("RML05_SAME_SEED_NONDETERMINISM")
    gpu=[]
    for j in range(3):
        elapsed,log=run(CUDA)
        if ("RML07_NATIVE_CUDA_Q15_LORA_PASS" not in log or
            "RML07_GPU_FORWARD_ON_CUDA True" not in log):
            raise RuntimeError("RML07_GPU_TENSOR_FELL_BACK_TO_HOST")
        gpu.append(elapsed)
    info={
      "schema":"rudy.rml05-rml07.native-process-pilot-benchmark.v1",
      "native_binary":str(BINARY),
      "supervised_real_train_cases":4,
      "real_q15_train_cases_total":432,
      "train_sample_lengths":[18,17,28,43],
      "train_family_count":1,
      "test_or_dev_rows_fitted":0,
      "human_gold":False,
      "rudy_supervised_lora_last4_repeated_runs":train,
      "rudy_supervised_lora_wall_median_seconds":statistics.median(x["wall_seconds"] for x in train),
      "cuda_gpu":"RTX 3070 Ti Laptop 8 GiB",
      "gpu_native_single_projection_cuda_smoke":True,
      "gpu_process_end_to_end_seconds":gpu,
      "gpu_process_median_seconds":statistics.median(gpu),
      "gpu_full_four_layer_training_benchmarked":False,
      "peak_vram_verified":False,
      "gpu_speedup_vs_equal_cpu_workload_verified":False,
      "cross_machine_benchmark_verified":False,
      "native_tokenizer_complete":False,
      "full_432_example_training_completed":False,
      "new_independent_evaluation":False,
      "production_approved":False,
      "release_decision":"NO_GO",
    }
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f:json.dump(info,f,indent=2)
    print(json.dumps(info,indent=2))
    return info

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--out",required=True)
    benchmark(a.parse_args().out)
