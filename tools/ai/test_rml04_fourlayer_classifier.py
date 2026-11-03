"""RML04 original mmBERT four-layer native LoRA classifier regression.

This suite actually executes native Rudy C11: all 6 attention heads per
layer 18..21, fused pretrained Wqkv/Wo LoRA, norm, GELU/gated MLP, and
frozen Q15 SunGuard verdict logits. It must produce PEFT-readable weights.
Only synthetic math target: no real labeled Q15 corpus/production approval.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA
from safetensors.torch import load_file
import torch

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/"build/rudy_mmbert_lora"
RUDY=ROOT/"build/Release/rudy.exe"
SCRIPT=ROOT/"tools/ai/rml04_native_fourlayer_verdict.rdy"
LAST=ROOT/"tools/ai/rml04_native_lastlayer_classifier.rdy"
WEIGHTS=BUILD/"rml04_fourlayer_native_peft.local.safetensors"
FIXTURE=BUILD/"rml04_fourlayer_verdict.local.safetensors"
PEFT=BUILD/"rml04_fourlayer_peft_package/rml03_peft_oracle.local.json"
ORIGINAL=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")

class FourLayerRudyClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for path in (RUDY,SCRIPT,LAST,WEIGHTS,FIXTURE,PEFT):
            if not path.is_file():
                raise FileNotFoundError(str(path))
        if checksum(ORIGINAL)!=CHECKPOINT_SHA:
            raise RuntimeError("Q15_BASE_CHECKPOINT_MUTATED")

    def test_native_four_layer_real_classifier_training_repeatable(self):
        checksums=[]
        for _ in range(2):
            result=subprocess.run([str(RUDY),str(SCRIPT)],cwd=str(ROOT),
                 capture_output=True,text=True,timeout=95)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn("RML04_FOUR_REAL_LAYERS_SUNGUARD_LORA_BACKWARD_PASS",result.stdout)
            oracle=re.findall(r"RML04_FOURLAYER_ORACLE_MSE\s+([\d.eE+-]+)",result.stdout)
            initial=re.findall(r"RML04_FOURLAYER_INITIAL_LOSS\s+([\d.eE+-]+)",result.stdout)
            final=re.findall(r"RML04_FOURLAYER_FINAL_LOSS\s+([\d.eE+-]+)",result.stdout)
            self.assertEqual(len(oracle),len(initial))
            self.assertEqual(len(initial),len(final))
            self.assertEqual(len(final),1)
            self.assertLess(float(oracle[0]),1e-5)
            self.assertLess(float(final[0]),float(initial[0]))
            checksums.append(checksum(WEIGHTS))
        self.assertEqual(checksums[0],checksums[1])

    def test_all_eight_trainable_modules_present_and_nonzero(self):
        w=load_file(str(WEIGHTS))
        self.assertEqual(len(w),16)
        parameter_count=0
        for i in range(18,22):
            for proj in ("Wqkv","Wo"):
                prefix=f"base_model.model.layers.{i}.attn.{proj}"
                a=w[f"{prefix}.lora_A.weight"]
                b=w[f"{prefix}.lora_B.weight"]
                self.assertEqual(tuple(a.shape),(8,384))
                self.assertEqual(tuple(b.shape),(1152 if proj=="Wqkv" else 384,8))
                self.assertGreater(int(torch.count_nonzero(b)),0)
                self.assertTrue(bool(torch.isfinite(a).all()))
                self.assertTrue(bool(torch.isfinite(b).all()))
                parameter_count+=a.numel()+b.numel()
        self.assertEqual(parameter_count,73728)

    def test_peft_loaded_native_four_layer_checkpoint_without_drift(self):
        r=json.loads(PEFT.read_text(encoding="utf-8"))
        self.assertEqual(r["native_adapter_sha256"],checksum(WEIGHTS))
        self.assertEqual(r["peft_adapter_sha256"],checksum(WEIGHTS))
        self.assertEqual(r["parent_checkpoint_sha256"],CHECKPOINT_SHA)
        self.assertTrue(r["real_pretrained_q15_encoder"])
        self.assertTrue(r["peft_loaded_all_tensors_exactly"])
        self.assertTrue(r["peft_forward_all_8_target_modules_effective"])
        self.assertEqual(r["peft_forward_max_delta_vs_manual"],0)
        self.assertFalse(r["neural_full_22_layer_rudy_train_complete"])
        self.assertFalse(r["production_approved"])

    def test_previous_layers_and_data_provenance_frozen(self):
        manifest=json.loads(FIXTURE.with_suffix(".manifest.local.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["fixture_sha256"],checksum(FIXTURE))
        self.assertEqual(manifest["trainable_lora_layers"],[18,19,20,21])
        self.assertEqual(manifest["trainable_lora_parameter_count"],73728)
        self.assertTrue(manifest["synthetic_numeric_logit_target"])
        self.assertEqual(manifest["q15_train_dev_test_records"],0)
        self.assertFalse(manifest["full_supervised_q15_training_complete"])
        self.assertEqual(checksum(ORIGINAL),CHECKPOINT_SHA)

    def test_one_last_layer_classification_backward_also_lands(self):
        proc=subprocess.run([str(RUDY),str(LAST)],cwd=str(ROOT),
                            capture_output=True,text=True,timeout=60)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertIn("RML04_LAST_LAYER_SUNGUARD_LOGIT_BACKWARD_PASS",proc.stdout)
        before=re.search(r"RML04_LAST_LAYER_SUNGUARD_INITIAL_LOSS\s+([\d.eE+-]+)",proc.stdout)
        after=re.search(r"RML04_LAST_LAYER_SUNGUARD_FINAL_LOSS\s+([\d.eE+-]+)",proc.stdout)
        self.assertIsNotNone(before)
        self.assertIsNotNone(after)
        self.assertGreater(float(before.group(1)),float(after.group(1)))

if __name__=="__main__":
    unittest.main()
