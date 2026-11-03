"""RML05/07 real TRAIN provenance and actual native Rudy supervised pilot.

Verifies 432 TRAINS, no DEV/TEST, original source SHA256, sample labels,
variable-length last-4-layer native gradient, PEFT roundtrip, CUDA LoRA,
process-only benchmarks. NO production / independent gold claim.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rml05_q15_token_train_bridge import read
from rudy_mmbert_checkpoint_contract import CHECKPOINT_SHA,checksum

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/"build/rudy_mmbert_lora"
CORPUS=BUILD/"rml05_q15_train_tokens.local.jsonl"
PILOT=BUILD/"rml05_real_train_pilot.local.safetensors"
NATIVE=BUILD/"rml05_real_train_native_adapter.local.safetensors"
PEFT=BUILD/"rml05_real_train_peft_package/rml03_peft_oracle.local.json"
BENCH=BUILD/"rml07_real_train_process_benchmark.local.json"
CUDA=ROOT/"tools/ai/rml07_q15_lora_cuda_probe.rdy"
RUDY=ROOT/"build/Release/rudy.exe"
SOURCE=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")

class RealQ15NativeTrainPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for p in (CORPUS,PILOT,NATIVE,PEFT,BENCH,RUDY):
            if not p.exists():raise FileNotFoundError(str(p))
        if checksum(SOURCE)!=CHECKPOINT_SHA:
            raise RuntimeError("RML05_ORIGINAL_Q15_CHECKPOINT_DRIFT")
        cls.rows,cls.manifest=read(CORPUS)
        cls.pilot=json.loads(PILOT.with_suffix(".manifest.local.json").read_text(encoding="utf-8"))
        cls.bench=json.loads(BENCH.read_text(encoding="utf-8"))
        cls.peft=json.loads(PEFT.read_text(encoding="utf-8"))

    def test_corpus_strict_432_train_and_36_families(self):
        m=self.manifest
        self.assertEqual(len(self.rows),432)
        self.assertEqual(m["records"],432)
        self.assertEqual((m["train"],m["dev"],m["test"]),(432,0,0))
        self.assertEqual(m["families"],36)
        self.assertEqual(m["languages"],{"id":144,"en":144,"id-en":144})
        self.assertEqual(m["source_kind"],{"info":108,"direct":108,"quote":108,"forward":108})
        self.assertEqual(m["verdict_counts"],{"ALLOW":216,"BLOCK":108,"REVIEW":108})
        self.assertEqual(m["data_provenance"]["source_checkpoint_sha256"],CHECKPOINT_SHA)
        self.assertFalse(m["human_gold"])
        self.assertFalse(m["production_approved"])
        self.assertFalse(m["complete_native_tokenizer"])
        self.assertEqual(m["release_decision"],"NO_GO")
        self.assertEqual(len({r["family_id"] for r in self.rows}),36)
        self.assertTrue(all(r["split"]=="train" for r in self.rows))

    def test_tokenizer_exact_labels_and_no_raw_text_in_corpus(self):
        verdicts=self.manifest["data_provenance"]["verdict_order"]
        self.assertEqual(verdicts,["ALLOW","REVIEW","BLOCK"])
        for r in self.rows:
            self.assertNotIn("text",r)
            self.assertNotIn("content",r)
            self.assertFalse(r["human_gold"])
            self.assertEqual(r["verdict"],verdicts[r["verdict_index"]])
            self.assertEqual(len(r["token_ids"]),r["n_tokens"])
            self.assertEqual(r["attention_mask"],[1]*len(r["token_ids"]))
            self.assertTrue(3<=r["n_tokens"]<=256)

    def test_tampered_corpus_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            fake=Path(temp)/"training.jsonl"
            fake.write_bytes(CORPUS.read_bytes()+b" ")
            fake.with_suffix(".manifest.local.json").write_bytes(
                CORPUS.with_suffix(".manifest.local.json").read_bytes())
            with self.assertRaises(ValueError):
                read(fake)

    def test_pilot_uses_real_ai_silver_train_labels_and_lengths(self):
        info=self.pilot
        self.assertEqual(info["samples"],4)
        self.assertEqual(info["sample_lengths"],[18,17,28,43])
        self.assertEqual(info["verdicts"],["ALLOW","BLOCK","ALLOW","REVIEW"])
        self.assertEqual(info["languages"],["id","en","id-en","id"])
        self.assertEqual(info["source_corpus_sha256"],self.manifest["corpus_sha256"])
        self.assertEqual(info["fixture_sha256"],checksum(PILOT))
        self.assertTrue(info["train_only"])
        self.assertTrue(info["features_extracted_by_offline_pytorch"])
        self.assertFalse(info["dev_or_test_consumed"])
        self.assertFalse(info["human_gold"])
        self.assertFalse(info["native_first_18_layers_implemented_for_this_pilot"])

    def test_supervised_native_four_steps_reduce_loss_and_same_seed_hash(self):
        runs=self.bench["rudy_supervised_lora_last4_repeated_runs"]
        self.assertEqual(len(runs),2)
        self.assertEqual(runs[0]["adapter_sha256"],runs[1]["adapter_sha256"])
        self.assertEqual(runs[1]["adapter_sha256"],checksum(NATIVE))
        for run in runs:
            self.assertEqual(len(run["loss_before"]),4)
            self.assertEqual(len(run["loss_after"]),4)
            for before,after in zip(run["loss_before"],run["loss_after"]):
                self.assertGreater(before,after)
        self.assertFalse(self.bench["full_432_example_training_completed"])
        self.assertFalse(self.bench["new_independent_evaluation"])

    def test_native_peft_checkpoint_16_tensors_and_all_eight_modules(self):
        from safetensors.torch import load_file
        weights=load_file(str(NATIVE))
        self.assertEqual(len(weights),16)
        self.assertEqual(self.peft["native_adapter_sha256"],checksum(NATIVE))
        self.assertEqual(self.peft["peft_adapter_sha256"],checksum(NATIVE))
        self.assertTrue(self.peft["peft_loaded_all_tensors_exactly"])
        self.assertTrue(self.peft["peft_forward_all_8_target_modules_effective"])
        self.assertEqual(self.peft["peft_forward_max_delta_vs_manual"],0)
        self.assertFalse(self.peft["neural_full_22_layer_rudy_train_complete"])

    def test_cuda_smoke_is_not_full_training_benchmark(self):
        self.assertTrue(self.bench["gpu_native_single_projection_cuda_smoke"])
        self.assertEqual(len(self.bench["gpu_process_end_to_end_seconds"]),3)
        self.assertFalse(self.bench["gpu_full_four_layer_training_benchmarked"])
        self.assertFalse(self.bench["peak_vram_verified"])
        self.assertFalse(self.bench["gpu_speedup_vs_equal_cpu_workload_verified"])
        self.assertEqual(self.bench["release_decision"],"NO_GO")
        output=subprocess.run([str(RUDY),str(CUDA)],cwd=str(ROOT),
                   capture_output=True,text=True,timeout=60)
        self.assertEqual(output.returncode,0,output.stderr)
        self.assertIn("RML07_NATIVE_CUDA_Q15_LORA_PASS",output.stdout)

if __name__=="__main__":
    unittest.main()
