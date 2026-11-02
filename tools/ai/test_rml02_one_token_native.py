"""Native Rudy 22-layer / 11-head single-token regression with exact Q15.

A genuine Rudy executable handles all 22 pretrained layers and 11 frozen
classification heads. Only the 1-token subcase is certified. THIS TEST DOES
NOT CLAIM multiple-token attention, RoPE, masking, autograd whole model,
dataset training, GPU throughput, or production approval.
"""
from __future__ import annotations
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rudy_mmbert_checkpoint_contract import CHECKPOINT_SHA,checksum

ROOT=Path(__file__).resolve().parents[2]
RUDY=ROOT/"build/Release/rudy.exe"
SCRIPT=ROOT/"tools/ai/rml02_one_token_22layers_11heads.rdy"
ENCODER=ROOT/"build/rudy_mmbert_lora/rml02_one_token_22layers.local.safetensors"
HEADS=ROOT/"build/rudy_mmbert_lora/rml02_one_token_11heads.local.safetensors"
SRC=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")

class NativeMMBertOneToken(unittest.TestCase):
    def test_tensor_fixtures_pinned_to_original_pretrained_model(self):
        enc=json.loads(ENCODER.with_suffix(".manifest.local.json").read_text(encoding="utf-8"))
        head=json.loads(HEADS.with_suffix(".manifest.local.json").read_text(encoding="utf-8"))
        self.assertEqual(enc["original_checkpoint_sha256"],CHECKPOINT_SHA)
        self.assertEqual(head["source_sha256"],CHECKPOINT_SHA)
        self.assertEqual(checksum(ENCODER),enc["fixture_sha256"])
        self.assertEqual(checksum(HEADS),head["file_sha256"])
        self.assertEqual(head["one_token_fixture_sha256"],enc["fixture_sha256"])
        self.assertEqual(enc["layers"],22)
        self.assertEqual(head["head_count"],11)
        self.assertEqual(enc["token_count"],1)
        self.assertFalse(enc["global_local_attention_multitoken_verified"])

    def test_actual_rudy_22layer_11head_forward_numeric_parity(self):
        self.assertTrue(SCRIPT.is_file() and RUDY.is_file())
        proc=subprocess.run([str(RUDY),str(SCRIPT)],cwd=str(ROOT),
                            capture_output=True,text=True,timeout=150)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertIn("RML02_NATIVE_22_LAYER_11_HEAD_ONE_TOKEN_PASS",proc.stdout)
        layers=[(int(k),float(v)) for k,v in re.findall(
                r"RML02_1TOKEN_LAYER_(\d+)_MSE\s+([\d.eE+-]+)",proc.stdout)]
        heads=[(k,float(v)) for k,v in re.findall(
                r"RML02_HEAD_([a-z_]+)_MSE\s+([\d.eE+-]+)",proc.stdout)]
        final=re.findall(r"RML02_1TOKEN_FINAL_MSE\s+([\d.eE+-]+)",proc.stdout)
        self.assertEqual([i for i,_ in layers],list(range(22)))
        self.assertEqual(len(heads),11)
        self.assertEqual(len(set(k for k,_ in heads)),11)
        self.assertEqual(len(final),1)
        self.assertLess(max(v for _,v in layers),2e-5)
        self.assertLess(float(final[0]),1e-5)
        self.assertLess(max(v for _,v in heads),1e-5)

    def test_oracle_is_not_fake_full_attention_coverage(self):
        enc=json.loads(ENCODER.with_suffix(".manifest.local.json").read_text(encoding="utf-8"))
        self.assertEqual(enc["attention_case"],
                         "single token only: softmax(V)=V regardless Q/K")
        self.assertFalse(enc["rudy_full_encoder_forward_verified"])
        self.assertFalse(enc["production_approved"])
        self.assertEqual(checksum(SRC),CHECKPOINT_SHA)

if __name__=="__main__":
    unittest.main()
