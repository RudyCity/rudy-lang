"""Freeze two explicit CUDA experimental paths for Rudy Q15.

- strict: MUST FAIL when softmax leaves CUDA (architecture blocker)
- mixed: permits CPU softmax fallback, retains strict input/logit checks,
  and is used for matched native-process benchmarks ONLY. No full-GPU claim.

Sources are generated from the separately named CUDA prototype; other
concurrent in-repository GPU experiments are not touched.
"""
from pathlib import Path
root=Path(__file__).resolve().parents[2]
strict=root/"tools/ai/rml07_q15_cuda_strict_20261103.rdy"
mixed=root/"tools/ai/rml07_q15_cuda_mixed_20261103.rdy"
if mixed.exists():raise FileExistsError("RML07_MIXED_PATH_ALREADY_EXISTS")
s=strict.read_text(encoding="utf-8")
term='        assert probability.is_cuda(), "RML07_GPU_SOFTMAX_HOST_FALLBACK"\n'
if s.count(term)!=4:raise ValueError("RML07_EXPECT_EXACTLY_4_SOFTMAX_GUARDS")
s=s.replace(term,"")
a="RML07_GPU_FOUR_LAYER_SUPERVISED_PASS"
if s.count(a)!=1:raise ValueError("RML07_PASS_MARKER_CHANGED")
s=s.replace(a,"RML07_MIXED_GPU_CPU_FOUR_LAYER_SUPERVISED_PASS")
mixed.write_text(s,encoding="utf-8")
print("RML07_STRICT_AND_MIXED_PATHS_SEPARATED",len(s))
