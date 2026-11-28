"""Run already-frozen Q15 native Rudy CUDA TRAIN segments with strict restart.

This Python script is an OPERATOR runner only. Model math, gradients,
AdamW and LoRA updates happen inside the real Rudy executable. It verifies
F64 optimizer state count/order and F32 PEFT adapter after each segment,
and seals append-only local receipts. Only TRAIN AI Silver 432 cases.

By design: start/end supplied explicitly, does not overwrite artifacts.
No evaluation on Q15 consumed DEV/TEST, never claims production fitness.
"""
from __future__ import annotations
import argparse,json,re,subprocess,time
from pathlib import Path

from safetensors.torch import load_file
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA

ROOT=Path(__file__).resolve().parents[2]
BIN=ROOT/"build/rml05-vs/Release/rudy.exe"
DIR=ROOT/"build/rudy_mmbert_lora/rml05_full432_native_segments"
LOCK=DIR/"shard_source_lock.local.json"
TOTAL=12

def run(start,end):
    if not 0<=start<end<=TOTAL:
        raise ValueError("RML05_INVALID_SEGMENT_RANGE")
    plan=json.loads(LOCK.read_text(encoding="utf-8"))
    if (plan["train_rows"]!=432 or plan["number_of_shards"]!=TOTAL
        or plan["dev_test_used"] or plan["human_gold"]
        or plan["rows_per_shard"]!=36):
        raise RuntimeError("RML05_SEGMENT_MANIFEST_UNTRUSTED")
    if not BIN.is_file():
        raise FileNotFoundError("RML05_F64_NATIVE_RUDY_BUILD_MISSING")
    for index in range(start,end):
        meta=plan["shards"][index]
        program=DIR/meta["source"]
        state=ROOT/meta["state_file"]
        adapter=ROOT/meta["peft_file"]
        receipt=DIR/f"shard_{index:02}_receipt.local.json"
        if any(p.exists() for p in (state,adapter,receipt)):
            raise FileExistsError("RML05_SHARD_ARTIFACT_ALREADY_PRESENT_REVIEW_BEFORE_RERUN:"+str(index))
        if checksum(program)!=meta["script_sha256"]:
            raise RuntimeError("RML05_SHARD_SOURCE_HASH_DRIFT:"+str(index))
        if index:
            prev=ROOT/plan["shards"][index-1]["state_file"]
            if not prev.is_file():
                raise FileNotFoundError("RML05_PREVIOUS_SEGMENT_MISSING:"+str(index))
            d=load_file(str(prev))
            if int(d["optimizer.step_count"].item())!=36*index or len(d)!=49:
                raise RuntimeError("RML05_PREV_OPTIMIZER_STATE_INVALID")
        t0=time.perf_counter()
        proc=subprocess.run([str(BIN),str(program)],cwd=str(ROOT),
             capture_output=True,text=True,timeout=140)
        elapsed=time.perf_counter()-t0
        marker=f"RML05_SHARD_DONE {index} "
        if proc.returncode!=0 or marker not in proc.stdout:
            raise RuntimeError("RML05_NATIVE_SHARD_FAILED_"+str(index)+
                " stdout="+proc.stdout[-500:]+
                " stderr="+proc.stderr[-900:])
        if not state.is_file() or not adapter.is_file():
            raise RuntimeError("RML05_SHARD_SUCCESS_WITHOUT_SAVED_STATE")
        values=load_file(str(state))
        tensors=load_file(str(adapter))
        if (len(values)!=49 or len(tensors)!=16
            or set(str(x.dtype) for x in values.values())!={"torch.float64"}
            or int(values["optimizer.step_count"].item())!=(index+1)*36):
            raise RuntimeError("RML05_F64_OPTIMIZER_STATE_TAMPER")
        progress=re.findall(r"RML05_SHARD_PROGRESS\s+(\d+)\s+([\d.eE+-]+)\s+(\d+)",proc.stdout)
        if len(progress)!=3:
            raise RuntimeError("RML05_NATIVE_THREE_PROGRESS_CHECKPOINTS_MISSING")
        result={
          "schema":"rudy.rml05.native-lastfour-train-36-records-segment.v1",
          "segment":index,"train_begin":index*36,
          "train_end_exclusive":(index+1)*36,
          "train_steps_completed":(index+1)*36,
          "source_sha256":checksum(program),
          "native_bin_sha256":checksum(BIN),
          "frozen_q15_source_sha256":CHECKPOINT_SHA,
          "native_state_f64_sha256":checksum(state),
          "peft_adapter_f32_sha256":checksum(adapter),
          "native_cuda_allocated_last_bytes":int(progress[-1][2]),
          "segment_train_only_ce_sum":float(progress[-1][1]),
          "wall_clock_seconds":elapsed,
          "no_prior_dev_test_used":True,
          "independent_human_gold_used":False,
          "training_math_backend":"Rudy C11 CUDA",
          "production_approved":False,
        }
        with receipt.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
        print("RML05_SEGMENT_CONFIRMED",index+1,"of",TOTAL,
              "rows",(index+1)*36,"elapsed_s",round(elapsed,2),
              "end_mem_mb",round(int(progress[-1][2])/1e6,1),
              "state_hash",result["native_state_f64_sha256"][:16],flush=True)
    return True

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",type=int,required=True)
    p.add_argument("--end",type=int,required=True)
    a=p.parse_args()
    run(a.start,a.end)
