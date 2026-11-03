"""Independent Rudy RML09 release gate and CUDA real-Q15 gradient regressions.

This suite requires actual historical 432-step checkpoint, original v5,
original shard0 state+separate replay, the real original PEFT export,
and the *isolated* GPU softmax Rudy binary. No DEV/TEST model evaluation
or simulated human reviewers are used.
"""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import rml09_independent_release_gate_20261103 as gate
from rudy_mmbert_checkpoint_contract import checksum

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"build/rudy_mmbert_lora/rml09_independent_evidence_gate_20261103.local.json"
REFERENCE=ROOT/"build/rudy_mmbert_lora/rml04_native_first_gradient.local.safetensors"
GPU_GRAD=ROOT/"build/rudy_mmbert_lora/rml09_cuda_native_first_gradient_20261103.local.safetensors"
GPU_REPORT=ROOT/"build/rudy_mmbert_lora/rml09_cuda_qk_independent_parity_20261103.local.json"
CUDA_RUDY=ROOT/"build/rml07-softmax/Release/rudy.exe"
CUDA_PROBE=ROOT/"tools/ai/rml09_cuda_q15_qk_gradient_20261103.rdy"

class ReleaseGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not OUT.is_file():raise FileNotFoundError(OUT)
        cls.locked=json.loads(OUT.read_text(encoding="utf-8"))

    def test_full432_and_no_go_all_gates(self):
        latest=gate.calculate()
        self.assertEqual(latest,self.locked)
        self.assertEqual(latest["training_samples"],432)
        self.assertEqual(latest["training_shards"],12)
        self.assertEqual(latest["optimizer_steps"],432)
        self.assertTrue(latest["peft_exact_interoperability"])
        self.assertTrue(latest["cuda_last36_original_adapter_byte_exact"])
        self.assertFalse(latest["production_approved"])
        self.assertEqual(latest["release_decision"],"NO_GO")
        self.assertFalse(latest["complete_native_mmbert_implementation"])
        self.assertEqual(latest["independent_human_review_count_verified"],0)
        self.assertIsNone(latest["model_quality_test_accuracy"])
        self.assertGreaterEqual(len(latest["blockers"]),8)

    def test_missing_original_receipt_explicitly_separate_from_replay(self):
        status=gate.calculate()
        self.assertFalse(status["first_shard_original_receipt_present"])
        self.assertTrue(status["first_shard_replay_separate_attestation_verified"])
        self.assertIn("all_original_segment_receipts",status["blockers"])
        self.assertEqual(status["first_shard_replay_hashes"]["state"],
                         checksum(gate.REPLAY["state_original"]))
        self.assertEqual(status["first_shard_replay_hashes"]["adapter"],
                         checksum(gate.REPLAY["adapter_original"]))

    def test_tampered_replay_fails_closed(self):
        mapping=dict(gate.REPLAY)
        mapping["state"]=gate.REPLAY["adapter"]
        with patch.object(gate,"REPLAY",mapping):
            with self.assertRaisesRegex(RuntimeError,"REPLAY_DIVERGENCE"):
                gate.calculate()

    def test_forged_peft_roundtrip_fails_closed(self):
        altered=gate._json(gate.PEFT)
        altered["peft_loaded_all_tensors_exactly"]=False
        with self.assertRaisesRegex(RuntimeError,"PEPT_ROUNDTRIP"):
            gate.calculate(peft_override=altered)

    def test_forged_432_training_steps_fails_closed(self):
        original=gate.audit(require_complete=True)
        forged=dict(original)
        forged["verified_optimizer_steps_contiguous"]=396
        with self.assertRaisesRegex(RuntimeError,"FULL432_NOT_INDEPENDENTLY"):
            gate.calculate(audit_override=forged)

    def test_gpu_replay_or_cuda_receipt_tamper_fails_closed(self):
        changed=gate._json(gate.CUDA)
        changed["cuda_adapter_byte_exact"]=False
        with self.assertRaisesRegex(RuntimeError,"CUDA_CONTRACT_UNVERIFIED"):
            gate.calculate(cuda_override=changed)

    def test_gold_packet_is_really_empty(self):
        status=gate.calculate()
        self.assertEqual(status["gold_packet_bytes"]["cases"],0)
        self.assertEqual(status["gold_packet_bytes"]["reviews"],0)
        self.assertFalse(status["gold_packet_nonempty_unverified"])
        self.assertIn("actual_human_gold_provenance_verified",status["blockers"])
        self.assertIn("new_independent_human_gold_test_results",status["blockers"])

    def test_real_q15_cuda_qk_lora_gradient_exact_replay(self):
        for path in (CUDA_RUDY,CUDA_PROBE,GPU_GRAD,REFERENCE,GPU_REPORT):
            self.assertTrue(path.is_file(),str(path))
        result=subprocess.run([str(CUDA_RUDY),str(CUDA_PROBE)],cwd=str(ROOT),
                 capture_output=True,text=True,timeout=85)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn("RML09_Q15_CUDA_QK_LORA_BACKWARD_PASS",result.stdout)
        self.assertNotIn("RML09_SOFTMAX_NOT_CUDA_RESIDENT",
                         result.stdout+result.stderr)
        self.assertEqual(checksum(GPU_GRAD),checksum(REFERENCE))
        report=json.loads(GPU_REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["native_gradient_sha256"],checksum(GPU_GRAD))
        self.assertGreater(report["gradient_cosine_similarity"],.999999)
        self.assertLess(report["gradient_relative_l2_error"],1e-6)
        self.assertLess(report["gradient_max_abs_difference"],1e-8)
        self.assertFalse(report["full_22_layer_training_complete"])

if __name__=="__main__":
    unittest.main()
