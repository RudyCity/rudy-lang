"""RML04 real original mmBERT Q/K LoRA gradient parity regression.

Tests native Rudy C11 autograd with immutable Q15 layer21 pretrained QKV,
fixed V, actual RoPE + row softmax, AdamW and independent PyTorch gradients.

No human-gold, no production approval or 22-layer supervised training.
"""
from __future__ import annotations
import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA
from rml04_compare_gradient_oracle import compare

ROOT=Path(__file__).resolve().parents[2]
RUDY=ROOT/"build/Release/rudy.exe"
SCRIPT=ROOT/"tools/ai/rml04_native_qk_attention_gradient.rdy"
BUILD=ROOT/"build/rudy_mmbert_lora"
GRAD=BUILD/"rml04_native_first_gradient.local.safetensors"
ADAPTER=BUILD/"rml04_attention_qk_native_adapter.local.safetensors"
FIXTURE=BUILD/"rml04_qk_gradient.local.safetensors"
REPORT=BUILD/"rml04_gradient_parity.local.json"
SOURCE=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")

class NativeAttentionLoRAGradient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for f in (RUDY,SCRIPT,GRAD,ADAPTER,FIXTURE,REPORT):
            if not f.is_file():raise FileNotFoundError(f)
        if checksum(SOURCE)!=CHECKPOINT_SHA:
            raise RuntimeError("RML04_IMMUTABLE_ORIGINAL_CHANGED")

    def test_real_native_attention_training_reproducible_and_decreasing(self):
        hashes=[]
        for _ in range(2):
            result=subprocess.run([str(RUDY),str(SCRIPT)],
                cwd=str(ROOT),capture_output=True,text=True,timeout=100)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn("RML04_REAL_QK_ROPE_SOFTMAX_LORA_BACKWARD_PASS",result.stdout)
            first=re.findall(r"RML04_REAL_QK_ATTENTION_INITIAL_LOSS\s+([\d.eE+-]+)",result.stdout)
            last=re.findall(r"RML04_REAL_QK_ATTENTION_FINAL_LOSS\s+([\d.eE+-]+)",result.stdout)
            self.assertEqual(len(first),1)
            self.assertEqual(len(last),1)
            self.assertGreater(float(first[0]),float(last[0]))
            self.assertLess(float(last[0]),.001511)
            hashes.append((checksum(GRAD),checksum(ADAPTER)))
        self.assertEqual(hashes[0],hashes[1])

    def test_native_attention_gradient_equals_independent_torch(self):
        r=json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(r["fixture_sha256"],checksum(FIXTURE))
        self.assertEqual(r["native_gradient_sha256"],checksum(GRAD))
        self.assertEqual(r["source_checkpoint_sha256"],CHECKPOINT_SHA)
        self.assertGreater(r["gradient_cosine_similarity"],.999999)
        self.assertLess(r["gradient_relative_l2_error"],1e-6)
        self.assertLess(r["gradient_max_abs_difference"],1e-8)
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/"parity.json"
            compare(FIXTURE,GRAD,output)
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8")),r)

    def test_original_frozen_and_no_training_production_claims(self):
        r=json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertTrue(r["frozen_value_branch"])
        self.assertTrue(r["trainable_qk_branch"])
        self.assertFalse(r["has_independent_human_gold"])
        self.assertFalse(r["production_approved"])
        self.assertFalse(r["full_22_layer_training_complete"])
        self.assertEqual(checksum(SOURCE),CHECKPOINT_SHA)
        from safetensors.torch import load_file
        adapter=load_file(str(ADAPTER))
        self.assertEqual(len(adapter),2)
        self.assertEqual(tuple(next(v for k,v in adapter.items()
                      if "lora_A" in k).shape),(8,384))
        self.assertEqual(tuple(next(v for k,v in adapter.items()
                      if "lora_B" in k).shape),(1152,8))

    def test_undifferentiated_sdpa_negative_control_fails_closed(self):
        src=SCRIPT.read_text(encoding="utf-8")
        before='return scores @ d["fixed.v"]'
        after='return torch.nn.functional.scaled_dot_product_attention(q,k,d["fixed.v"])'
        self.assertEqual(src.count(before),1)
        with tempfile.NamedTemporaryFile(
           "w",suffix=".rdy",encoding="utf-8",dir=BUILD,
           delete=False) as f:
            testpath=Path(f.name)
            f.write(src.replace(before,after))
        try:
            outcome=subprocess.run([str(RUDY),str(testpath)],
                cwd=str(ROOT),capture_output=True,text=True,timeout=100)
            self.assertNotEqual(outcome.returncode,0)
            self.assertNotIn("RML04_REAL_QK_ROPE_SOFTMAX_LORA_BACKWARD_PASS",
                             outcome.stdout)
        finally:
            testpath.unlink(missing_ok=True)

if __name__=="__main__":
    unittest.main()
