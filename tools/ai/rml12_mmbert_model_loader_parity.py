"""RML12 native read-only mmap loader independent parity (Python is oracle only)."""
from __future__ import annotations
import ctypes as C
import hashlib
import json
from pathlib import Path
import struct
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tools/ai"))
from rudy_mmbert_checkpoint_contract import read_header,inspect,CHECKPOINT_SHA
MODEL=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")
LIB=ROOT/"build/rml12-mmbert/cargo/debug/rudy_mmbert_safetensors.dll"
OUT=ROOT/"build/rml12-mmbert/model-loader-parity.json"

def main():
    t0=time.perf_counter()
    lib=C.CDLL(str(LIB))
    lib.rudy_mmbert_model_load.argtypes=[C.c_char_p,C.c_char_p]
    lib.rudy_mmbert_model_load.restype=C.c_void_p
    lib.rudy_mmbert_model_free.argtypes=[C.c_void_p]
    lib.rudy_mmbert_model_tensor.argtypes=[
        C.c_void_p,C.c_char_p,C.POINTER(C.POINTER(C.c_uint8)),
        C.POINTER(C.c_size_t),C.POINTER(C.c_size_t),C.c_size_t,
        C.POINTER(C.c_size_t),C.POINTER(C.c_uint32)]
    lib.rudy_mmbert_model_tensor.restype=C.c_int32
    lib.rudy_mmbert_embedding_gather.argtypes=[
        C.c_void_p,C.POINTER(C.c_uint32),C.c_size_t,
        C.POINTER(C.c_float),C.c_size_t]
    lib.rudy_mmbert_embedding_gather.restype=C.c_int32

    model=lib.rudy_mmbert_model_load(str(MODEL).encode(),CHECKPOINT_SHA.encode())
    if not model:raise AssertionError("MODEL_PINNED_LOAD_FAILED")
    errors=[]
    try:
        oracle=read_header(MODEL)
        meta=inspect(MODEL)
        if meta["tensor_count"]!=156:raise AssertionError("BAD_ORACLE_TENSORS")
        for name,desc in oracle.items():
            ptr=C.POINTER(C.c_uint8)()
            length=C.c_size_t()
            dims=(C.c_size_t*8)()
            rank=C.c_size_t()
            dtype=C.c_uint32()
            rc=lib.rudy_mmbert_model_tensor(model,name.encode(),C.byref(ptr),
                    C.byref(length),dims,8,C.byref(rank),C.byref(dtype))
            if rc!=0:errors.append((name,rc));continue
            actual_shape=[dims[i] for i in range(rank.value)]
            if actual_shape!=desc["shape"] or dtype.value!=1:
                errors.append((name,"dtype or shape mismatch"))
            expected_byte_len=desc["data_offsets"][1]-desc["data_offsets"][0]
            if length.value!=expected_byte_len:
                errors.append((name,"bytes mismatch"))
        ids=[2,25612,2134,1,0,255999,42]
        inputs=(C.c_uint32*len(ids))(*ids)
        output=(C.c_float*(len(ids)*384))()
        rc=lib.rudy_mmbert_embedding_gather(model,inputs,len(ids),output,len(output))
        if rc!=0:raise AssertionError(f"GATHER_ERROR:{rc}")
        head=oracle["encoder.embeddings.tok_embeddings.weight"]
        base=8+struct.unpack("<Q",MODEL.open("rb").read(8))[0]+head["data_offsets"][0]
        with MODEL.open("rb") as f:
            for j,tid in enumerate(ids):
                f.seek(base+tid*384*4)
                raw=f.read(384*4)
                reference=struct.unpack("<384f",raw)
                for k,(x,y) in enumerate(zip(reference,output[j*384:(j+1)*384])):
                    if x!=y:
                        errors.append((f"embedding[{tid},{k}]","byte drift"))
                        break
        fake=(C.c_uint32*1)(256000)
        one=(C.c_float*384)()
        if lib.rudy_mmbert_embedding_gather(model,fake,1,one,384)!=-2:
            errors.append(("bad-id","not rejected"))
        missing_ptr=C.POINTER(C.c_uint8)()
        sz=C.c_size_t();shape=(C.c_size_t*8)();rank=C.c_size_t();dtype=C.c_uint32()
        if lib.rudy_mmbert_model_tensor(model,b"encoder.layers.22.attn.Wqkv.weight",
             C.byref(missing_ptr),C.byref(sz),shape,8,C.byref(rank),C.byref(dtype))!=-3:
            errors.append(("unknown tensor","not rejected"))
    finally:
        lib.rudy_mmbert_model_free(model)
    wrong=lib.rudy_mmbert_model_load(str(MODEL).encode(),b"0"*64)
    if wrong:
        lib.rudy_mmbert_model_free(wrong)
        errors.append(("wrong-model-sha","not rejected"))
    result={
      "schema":"rudy.rml12.native-mmbert-readonly-mmap-model-parity.v1",
      "checkpoint_sha256":CHECKPOINT_SHA,
      "tensor_count_verified":len(oracle),
      "encoder_layers":22,"heads":11,
      "embedding_rows_verified":len(ids),
      "embedding_f32_elements_compared":len(ids)*384,
      "errors":errors,
      "elapsed_seconds":round(time.perf_counter()-t0,3),
      "native_model_full_forward_implemented":False,
      "model_released":False
    }
    if OUT.exists():raise FileExistsError("RML12_OUTPUT_IMMUTABLE")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
    return 0 if not errors else 1
if __name__=="__main__":
    raise SystemExit(main())
