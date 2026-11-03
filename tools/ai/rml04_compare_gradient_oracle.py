"""Compare native Rudy attention LoRA-B gradients to PyTorch autograd.

The checkpoint, numeric input, frozen V, and initial native A/B are read
from immutable local research fixtures. THIS IS AN INDEPENDENT DIFFERENTIAL
GRADIENT TEST; Python is never used to train the native Rudy adapter.

The test fails on invalid shape, wrong sign, or significant numeric drift.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from safetensors.torch import load_file
from rudy_mmbert_checkpoint_contract import CHECKPOINT_SHA,checksum

def compare(fixture,gradients,out):
    fixture=Path(fixture);gradients=Path(gradients);out=Path(out)
    if out.exists():raise FileExistsError("RML04_GRADIENT_PARITY_ALREADY_SEALED")
    torch.set_num_threads(2)
    data=load_file(str(fixture))
    native=load_file(str(gradients))
    device=torch.device("cpu")
    dtype=torch.float64
    x=data["input"].to(dtype)
    W=data["Wqkv.weight"].to(dtype)
    A=native["native.initial_A"].to(dtype)
    B=native["native.initial_B"].to(dtype).clone().requires_grad_(True)
    if (tuple(A.shape)!=(8,384) or tuple(B.shape)!=(1152,8)
        or tuple(native["native.first_step_grad_B"].shape)!=(1152,8)
        or not torch.all(B==0)):
        raise ValueError("RML04_NATIVE_GRADIENT_SNAPSHOT_SHAPE_OR_INIT_INVALID")
    h=torch.nn.functional.layer_norm(
        x,(384,),data["attnorm.weight"].to(dtype),None,1e-5)
    projected=h@W+2.*((h@A.T)@B.T)
    q=((projected@data["select.q"].to(dtype)).reshape(1,128) @
       data["rope"].to(dtype)).reshape(2,64)
    k=((projected@data["select.k"].to(dtype)).reshape(1,128) @
       data["rope"].to(dtype)).reshape(2,64)
    prob=torch.softmax((q@k.T)*.125,dim=-1)
    attn=prob@data["fixed.v"].to(dtype)
    ref_loss=torch.nn.functional.mse_loss(attn,data["synthetic.target"].to(dtype))
    ref_loss.backward()
    g_ref=B.grad.detach()
    g_rudy=native["native.first_step_grad_B"].to(dtype)
    residual=(g_ref-g_rudy).abs()
    max_abs=float(residual.max())
    l2_ratio=float(torch.linalg.norm(g_rudy-g_ref)/
                   torch.linalg.norm(g_ref).clamp(min=1e-15))
    cos=float(torch.nn.functional.cosine_similarity(
        g_ref.flatten(),g_rudy.flatten(),dim=0))
    ref_norm=float(torch.linalg.norm(g_ref))
    rudy_norm=float(torch.linalg.norm(g_rudy))
    report={
        "schema":"rudy.rml04.native-gradient-pytorch-differential.v1",
        "source_checkpoint_sha256":CHECKPOINT_SHA,
        "fixture_sha256":checksum(fixture),
        "native_gradient_sha256":checksum(gradients),
        "frozen_value_branch":True,
        "trainable_qk_branch":True,
        "oracle_loss":float(ref_loss.detach()),
        "torch_reference_gradient_norm":ref_norm,
        "rudy_gradient_norm":rudy_norm,
        "gradient_cosine_similarity":cos,
        "gradient_max_abs_difference":max_abs,
        "gradient_relative_l2_error":l2_ratio,
        "has_independent_human_gold":False,
        "production_approved":False,
        "full_22_layer_training_complete":False,
    }
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
    if not (cos>.999 and l2_ratio<.01 and max_abs<1e-5):
        raise RuntimeError("RML04_NATIVE_GRADIENT_PARITY_FAIL")

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--fixture",required=True)
    a.add_argument("--native",required=True)
    a.add_argument("--out",required=True)
    arg=a.parse_args()
    compare(arg.fixture,arg.native,arg.out)
