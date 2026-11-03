"""Native Rudy exact four-layer Q15 supervised CUDA parity and negative control.

References 432 train-only corpus, four genuine AI-silver labels pilot,
full native 8-module PEFT adapter, same-workload CPU/CUDA checksum, and
no extrapolated VRAM/throughput claim.
"""
from __future__ import annotations
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rudy_mmbert_checkpoint_contract import checksum
ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/"build/rudy_mmbert_lora"
RUDY=ROOT/"build/Release/rudy.exe"
CPU=BUILD/"rml05_real_train_native_adapter.local.safetensors"
CUDA=BUILD/"rml07_cuda_strict_adapter_20261103.local.safetensors"
BENCH=BUILD/"rml07_q15_matched_mixed_benchmark_20261103.local.json"
SOURCE=ROOT/"tools/ai/rml07_q15_cuda_mixed_20261103.rdy"

class ExactMatchedCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for file in (CPU,CUDA,BENCH,SOURCE,RUDY):
            if not file.exists():raise FileNotFoundError(str(file))
        cls.bench=json.loads(BENCH.read_text(encoding="utf-8"))

    def test_exact_adapter_hash_cpu_cuda(self):
        self.assertEqual(checksum(CPU),checksum(CUDA))
        self.assertEqual(checksum(CPU),self.bench["adapter_sha256"])
        self.assertEqual(len(self.bench["cpu"]),2)
        self.assertEqual(len(self.bench["cuda"]),2)
        for kind in ("cpu","cuda"):
            self.assertEqual(len({v["sha256"] for v in self.bench[kind]}),1)
            for run in self.bench[kind]:
                self.assertEqual(len(run["loss_before"]),4)
                self.assertEqual(len(run["loss_after"]),4)
                self.assertTrue(all(b>a for b,a in zip(run["loss_before"],run["loss_after"])))

    def test_median_performance_is_not_genuine_gpu_kernel_profiling(self):
        r=self.bench
        self.assertTrue(r["same_native_supervised_q15_train_workload"])
        self.assertTrue(r["gpu_cuda_logits_assertions_passed"])
        self.assertGreater(r["observed_cpu_to_cuda_wall_ratio"],0)
        self.assertGreater(r["cpu_median_wall_seconds"],0)
        self.assertGreater(r["cuda_median_wall_seconds"],0)
        self.assertTrue(r["whole_gpu_used_memory_only_not_process_attributed"])
        self.assertFalse(r["cuda_backprop_every_kernel_verified_gpu_resident"])
        self.assertFalse(r["gpu_kernel_timeline_collected"])
        self.assertFalse(r["precise_peak_vram_verified"])
        self.assertFalse(r["full_432_example_training_completed"])
        self.assertFalse(r["model_quality_benchmark"])
        self.assertFalse(r["independent_human_gold"])
        self.assertEqual(r["release_decision"],"NO_GO")

    def test_cuda_real_fourlayer_supervised_training_executable(self):
        run=subprocess.run([str(RUDY),str(SOURCE)],cwd=str(ROOT),
                 capture_output=True,text=True,timeout=100)
        self.assertEqual(run.returncode,0,run.stderr)
        self.assertIn("RML07_MIXED_GPU_CPU_FOUR_LAYER_SUPERVISED_PASS",run.stdout)
        self.assertIn("RML07_GPU_ACTUAL NVIDIA",run.stdout)
        self.assertEqual(checksum(CPU),checksum(CUDA))

    def test_strict_cuda_path_detects_softmax_cpu_fallback(self):
        strict=ROOT/"tools/ai/rml07_q15_cuda_strict_20261103.rdy"
        self.assertTrue(strict.exists())
        run=subprocess.run([str(RUDY),str(strict)],cwd=str(ROOT),
                           capture_output=True,text=True,timeout=60)
        self.assertNotEqual(run.returncode,0)
        self.assertIn("RML07_GPU_SOFTMAX_HOST_FALLBACK",run.stderr+run.stdout)
        self.assertFalse(self.bench["full_native_gpu_execution_proven"])
        self.assertTrue(self.bench["gpu_softmax_host_fallback_detected"])

    def test_cuda_input_device_negative_control(self):
        raw=SOURCE.read_text(encoding="utf-8")
        term='d["sample0.layer17"].to_gpu()'
        self.assertEqual(raw.count(term),1)
        with tempfile.NamedTemporaryFile("w",encoding="utf-8",suffix=".rdy",
                 dir=BUILD,delete=False) as f:
            trial=Path(f.name);f.write(raw.replace(term,"# removed input GPU move",1))
        try:
            output=subprocess.run([str(RUDY),str(trial)],cwd=str(ROOT),
                       capture_output=True,text=True,timeout=95)
            self.assertNotEqual(output.returncode,0)
            self.assertNotIn("RML07_MIXED_GPU_CPU_FOUR_LAYER_SUPERVISED_PASS",output.stdout)
        finally:
            trial.unlink(missing_ok=True)

if __name__=="__main__":unittest.main()
