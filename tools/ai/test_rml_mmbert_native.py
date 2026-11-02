"""RML-00/01/03 real Q15 checkpoint and native Rudy LoRA verification.

Requires pinned local Q15 v5, the real Rudy executable, and completed
native-produced research artifacts. Fail closed: no synthetic test is
misrepresented as a blind real-world benchmark. No external downloads.
"""
from __future__ import annotations
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rudy_mmbert_checkpoint_contract import (
    inspect,read_header,checksum,CHECKPOINT_SHA)
from rml03_eight_projection_fixture import run as make_fixture

ROOT=Path(__file__).resolve().parents[2]
CKPT=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")
U=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-v5-sunguard-q15u-paired-research/adapter.safetensors")
MODEL_REPORT=ROOT/"build/rudy_mmbert_lora/rml01_model_contract.local.json"
FIXTURE=ROOT/"build/rudy_mmbert_lora/rml03_real_8proj.local.safetensors"
NATIVE=ROOT/"build/rudy_mmbert_lora/rml03_native_peft_seed2011.local.safetensors"
PEFT_REPORT=ROOT/"build/rudy_mmbert_lora/rml03_peft_seed2011_package/rml03_peft_oracle.local.json"
RUDY=ROOT/"build/Release/rudy.exe"
RUDY_SCRIPT=ROOT/"tools/ai/rml03_real_mmbert_native_8proj.rdy"

class TestRudyNativeMMBert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not all(x.exists() for x in (CKPT,U,MODEL_REPORT,FIXTURE,NATIVE,PEFT_REPORT,RUDY)):
            raise FileNotFoundError("RML0_REQUIRED_REAL_Q15_OR_NATIVE_RUDY_ARTIFACT_MISSING")
        cls.manifest=json.loads(MODEL_REPORT.read_text(encoding="utf-8"))
        cls.peft=json.loads(PEFT_REPORT.read_text(encoding="utf-8"))

    def test_full_model_header_pinned_and_all_layers_covered(self):
        result=inspect(CKPT,U)
        self.assertEqual(result,self.manifest)
        self.assertEqual(result["tensor_count"],156)
        self.assertEqual(result["head_count"],11)
        self.assertEqual(result["encoder_layers"],22)
        self.assertEqual(result["lora_parameter_count"],73728)
        self.assertEqual(result["model_sha256"],CHECKPOINT_SHA)
        self.assertEqual(len(result["lora_targets"]),8)

    def test_source_offsets_valid_and_adapter_is_exact_peft(self):
        from safetensors.torch import load_file
        weights=load_file(str(NATIVE))
        self.assertEqual(len(weights),16)
        for layer in (18,19,20,21):
            for m in ("Wqkv","Wo"):
                a=f"base_model.model.layers.{layer}.attn.{m}.lora_A.weight"
                b=f"base_model.model.layers.{layer}.attn.{m}.lora_B.weight"
                self.assertEqual(tuple(weights[a].shape),(8,384))
                self.assertEqual(tuple(weights[b].shape),
                                 (1152 if m=="Wqkv" else 384,8))
                self.assertTrue(weights[a].isfinite().all().item())
                self.assertTrue(weights[b].isfinite().all().item())
        self.assertEqual(checksum(NATIVE),self.peft["peft_adapter_sha256"])
        self.assertTrue(self.peft["peft_loaded_all_tensors_exactly"])
        self.assertTrue(self.peft["peft_forward_all_8_target_modules_effective"])
        self.assertEqual(self.peft["peft_forward_max_delta_vs_manual"],0.0)
        self.assertFalse(self.peft["neural_full_22_layer_rudy_train_complete"])

    def test_corrupt_safetensors_header_fails_closed(self):
        for raw in (b"",b"bad",b"\xff"*8,
                    (999999999).to_bytes(8,"little")+b"{}"):
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/"corrupt.safetensors"
                p.write_bytes(raw)
                with self.assertRaises(ValueError):
                    read_header(p)

    def test_expected_hash_pinned_not_just_shapes(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/"fake.safetensors"
            p.write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
            with self.assertRaises(ValueError):
                inspect(p)

    def test_real_rudy_native_reproducible_8_projections(self):
        self.assertIn("random.seed(2011)",RUDY_SCRIPT.read_text(encoding="utf-8"))
        values=[]
        for _ in range(2):
            proc=subprocess.run([str(RUDY),str(RUDY_SCRIPT)],
                 cwd=str(ROOT),capture_output=True,text=True,timeout=100)
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertIn("RML03_PRETRAINED_8_OF_8_FORWARD_PARITY_PASS",proc.stdout)
            self.assertIn("RML03_8_PRETRAINED_PROJECTIONS_NATIVE_TRAIN_AND_PEFT_EXPORT_PASS",
                          proc.stdout)
            values.append(checksum(NATIVE))
        self.assertEqual(values[0],values[1])
        self.assertEqual(values[0],self.peft["native_adapter_sha256"])

    def test_native_export_is_standard_safetensors(self):
        from safetensors import safe_open
        with safe_open(str(NATIVE),framework="pt",device="cpu") as f:
            names=list(f.keys())
            self.assertEqual(len(names),16)
            self.assertTrue(all("base_model.model.layers." in n for n in names))
        self.assertTrue(self.peft["no_python_training"])
        self.assertFalse(self.peft["production_approved"])

    def test_frozen_original_still_intact_after_native_training(self):
        self.assertEqual(checksum(CKPT),CHECKPOINT_SHA)
        self.assertEqual(self.manifest["parent_q15u_adapter"]["sha256"],
                         checksum(U))

if __name__=="__main__":
    unittest.main()
