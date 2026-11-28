"""RML05 full 432 native completion + RML07 isolated CUDA gate regression.

This test NEVER refits the model or edits original checkpoints. It uses
sha-locked local 432 state/PEFT artefacts and replays one four-label
strict CUDA native script in the NEW isolated Rudy build.
"""
from __future__ import annotations
import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rml05_audit_full432_native import audit,_check_full_tensor
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"build/rudy_mmbert_lora"
STATES=BASE/"rml05_full432_native_segments"
CUDA=ROOT/"build/rml07-softmax/Release/rudy.exe"
GPU_DLL=CUDA.with_name("rudy_cuda.dll")
STRICT=ROOT/"tools/ai/rml07_q15_cuda_strict_20261103.rdy"
RUN=BASE/"rml07_fullshard11_cuda_softmax_20261103.local.json"
PEFT=BASE/"rml05_full432_final_peft_20261103/rml03_peft_oracle.local.json"

class Full432RudyCompletion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for path in (CUDA,GPU_DLL,STRICT,RUN,PEFT):
            if not path.is_file():raise FileNotFoundError(str(path))
        cls.gpu=json.loads(RUN.read_text(encoding="utf-8"))
        cls.peft=json.loads(PEFT.read_text(encoding="utf-8"))

    def test_432_state_verified_with_original_11_receipts(self):
        r=audit(require_complete=True)
        self.assertEqual(r["train_only_rows"],432)
        self.assertEqual(r["dev_test_rows"],0)
        self.assertEqual(r["human_gold_rows"],0)
        self.assertEqual(r["segments_with_verified_state_and_peft"],12)
        self.assertEqual(r["segments_with_valid_receipt"],11)
        self.assertEqual(r["verified_optimizer_steps_contiguous"],432)
        self.assertTrue(r["full432_state_evidence_complete"])
        self.assertFalse(r["has_all_12_receipts"])
        self.assertFalse(r["production_approved"])
        self.assertEqual(r["release_decision"],"NO_GO")

    def test_shard_00_independent_replay_byte_identical(self):
        for kind in ("state_f64","adapter_f32"):
            old=STATES/f"shard_00_{kind}.local.safetensors"
            replay=STATES/f"shard_00_replay_20261103_{kind}.local.safetensors"
            self.assertEqual(checksum(old),checksum(replay))

    def test_native_432_adapter_valid_real_peft(self):
        final=STATES/"shard_11_adapter_f32.local.safetensors"
        r=self.peft
        self.assertEqual(checksum(final),r["native_adapter_sha256"])
        self.assertEqual(r["native_adapter_sha256"],r["peft_adapter_sha256"])
        self.assertTrue(r["peft_loaded_all_tensors_exactly"])
        self.assertTrue(r["peft_forward_all_8_target_modules_effective"])
        self.assertEqual(r["trainable_encoder_lora_parameters"],73728)
        self.assertFalse(r["neural_full_22_layer_rudy_train_complete"])

    def test_full_native_cuda_softmax_last_shard_parity(self):
        r=self.gpu
        self.assertTrue(r["all_four_layer_cuda_softmax_is_cuda_assertions_passed"])
        self.assertEqual(r["source_optimizer_step"],396)
        self.assertEqual(r["final_optimizer_step"],432)
        self.assertEqual(r["real_train_examples"],36)
        self.assertTrue(r["cuda_adapter_byte_exact"])
        self.assertEqual(r["source_final_adapter_sha256"],r["cuda_final_adapter_sha256"])
        self.assertEqual(r["cuda_final_adapter_sha256"],
            checksum(STATES/"shard_11_adapter_f32.local.safetensors"))
        self.assertGreater(r["wall_clock_seconds"],0)
        self.assertGreater(r["native_cuda_allocator_highest_sampled_bytes"],0)
        self.assertLess(r["native_cuda_allocator_highest_sampled_bytes"],8192*1024*1024)
        self.assertIsNone(r["process_specific_nvidia_smi_max_sample_mib"])
        self.assertTrue(r["not_a_gpu_kernel_timeline"])
        self.assertFalse(r["production_approved"])

    def test_isolated_rudy_strict_cuda_softmax_no_fallback(self):
        proc=subprocess.run([str(CUDA),str(STRICT)],cwd=str(ROOT),
                            capture_output=True,text=True,timeout=90)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertIn("RML07_GPU_FOUR_LAYER_SUPERVISED_PASS",proc.stdout)
        self.assertNotIn("RML07_GPU_SOFTMAX_HOST_FALLBACK",
                         proc.stdout+proc.stderr)

    def test_optimizer_step_invariant_fails_closed(self):
        with self.assertRaisesRegex(ValueError,"STEP_COUNT_MISMATCH"):
            _check_full_tensor(STATES/"shard_11_state_f64.local.safetensors",431)

if __name__=="__main__":
    unittest.main()
