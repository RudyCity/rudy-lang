"""RML-02 native Rudy multi-token mmBERT validation and mask ablations.

Tests:
- real 2-token 22 layers + 11 heads with Rudy-native RoPE and SDPA
- real 8-token 1-pad 22 layers + 11 heads
- real 129-token local-vs-global SDPA using real Q15 layer1 rotated Q/K/V
- negative control: deliberately remove padding/local mask and ensure FAIL.
These are numerical forward tests only; NO full-model backward claim.
"""
from __future__ import annotations
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rudy_mmbert_checkpoint_contract import CHECKPOINT_SHA,checksum

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/"build/rudy_mmbert_lora"
RUDY=ROOT/"build/Release/rudy.exe"
CHECKPOINT=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")
DATA={
 "two":(BUILD/"rml02_2token_attention.local.safetensors",
         ROOT/"tools/ai/rml02_native_two_token_22layers.rdy",
         "RML02_NATIVE_2TOK_22LAYER_11HEAD_ROPE_SDPA_PASS"),
 "eight":(BUILD/"rml02_8token_padded_attention.local.safetensors",
           ROOT/"tools/ai/rml02_native_eight_token_masked.rdy",
           "RML02_NATIVE_8TOK_MASKED_22LAYER_11HEAD_ROPE_SDPA_PASS"),
 "window":(BUILD/"rml02_window129.local.safetensors",
            ROOT/"tools/ai/rml02_native_window129_sdpa.rdy",
            "RML02_NATIVE_WINDOW129_LOCAL_GLOBAL_SDPA_PASS"),
}

def execute(path,timeout=100):
    return subprocess.run([str(RUDY),str(path)],cwd=str(ROOT),
                          capture_output=True,text=True,timeout=timeout)

def capture(pattern,output):
    found=re.findall(pattern,output)
    if not found:raise AssertionError(f"MISSING_NATIVE_TRACE: {pattern}")
    return [float(v) for v in found]

class TestNativeRudyMultitoken(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RUDY.exists():raise FileNotFoundError("RUDY_BINARY_MISSING")
        for _,(artifact,script,_) in DATA.items():
            if not artifact.exists() or not script.exists():
                raise FileNotFoundError(str(artifact))
        if checksum(CHECKPOINT)!=CHECKPOINT_SHA:
            raise RuntimeError("ORIGINAL_Q15_CHECKPOINT_CHANGED")

    def test_2token_22layers_11heads_and_rope_native(self):
        data,script,marker=DATA["two"]
        manifest=json.loads(data.with_suffix(".manifest.local.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["sequence_length"],2)
        self.assertEqual(checksum(data),manifest["fixture_sha256"])
        process=execute(script)
        self.assertEqual(process.returncode,0,process.stderr)
        self.assertIn(marker,process.stdout)
        layers=capture(r"RML02_2TOK_LAYER_\d+_MSE\s+([\d.eE+-]+)",process.stdout)
        heads=capture(r"RML02_2TOK_HEAD_[a-z_]+_MSE\s+([\d.eE+-]+)",process.stdout)
        self.assertEqual(len(layers),22)
        self.assertEqual(len(heads),11)
        self.assertLess(max(layers),5e-5)
        self.assertLess(max(heads),1e-5)

    def test_8token_real_padding_and_11heads(self):
        data,script,marker=DATA["eight"]
        manifest=json.loads(data.with_suffix(".manifest.local.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["padding_tested"])
        self.assertEqual(manifest["sequence_length"],8)
        self.assertEqual(checksum(data),manifest["fixture_sha256"])
        src=script.read_text(encoding="utf-8")
        self.assertEqual(src.count('d["trace.attention_mask"]'),132)
        process=execute(script)
        self.assertEqual(process.returncode,0,process.stderr)
        self.assertIn(marker,process.stdout)
        layers=capture(r"RML02_8TOK_MASKED_LAYER_\d+_MSE\s+([\d.eE+-]+)",process.stdout)
        heads=capture(r"RML02_8TOK_MASKED_HEAD_[a-z_]+_MSE\s+([\d.eE+-]+)",process.stdout)
        self.assertEqual(len(layers),22)
        self.assertEqual(len(heads),11)
        self.assertLess(max(layers),2e-4)
        self.assertLess(max(heads),3e-5)

    def test_local_vs_global_at_sequence_129(self):
        data,script,marker=DATA["window"]
        manifest=json.loads(data.with_suffix(".manifest.local.json").read_text(encoding="utf-8"))
        self.assertEqual(checksum(data),manifest["fixture_sha256"])
        self.assertEqual(manifest["seq_len"],129)
        self.assertEqual(manifest["window_radius"],64)
        self.assertFalse(manifest["native_rotary_129_tested"])
        process=execute(script)
        self.assertEqual(process.returncode,0,process.stderr)
        self.assertIn(marker,process.stdout)
        local=capture(r"RML02_NATIVE_WINDOW129_LOCAL_MSE\s+([\d.eE+-]+)",process.stdout)
        glob=capture(r"RML02_NATIVE_WINDOW129_GLOBAL_MSE\s+([\d.eE+-]+)",process.stdout)
        delta=capture(r"RML02_NATIVE_WINDOW129_LOCAL_V_GLOBAL_MSE\s+([\d.eE+-]+)",process.stdout)
        self.assertLess(local[0],1e-10)
        self.assertLess(glob[0],1e-10)
        self.assertGreater(delta[0],0.001)

    def test_local_mask_removal_negative_control_must_fail(self):
        source=DATA["window"][1].read_text(encoding="utf-8")
        self.assertEqual(source.count('d["mask.local"]'),6)
        ablated=source.replace('d["mask.local"]','d["mask.global"]')
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",
                 suffix=".rdy",dir=BUILD,delete=False) as output:
            path=Path(output.name);output.write(ablated)
        try:
            failed=execute(path,timeout=90)
            self.assertNotEqual(failed.returncode,0,"LOCAL_MASK_NEGATIVE_CONTROL_FALSE_PASS")
            self.assertIn("local sliding-window attention differs",failed.stdout+failed.stderr)
        finally:path.unlink(missing_ok=True)

    def test_padding_mask_removal_negative_control_must_fail(self):
        source=DATA["eight"][1].read_text(encoding="utf-8")
        self.assertEqual(source.count(',d["trace.attention_mask"]'),132)
        ablated=source.replace(',d["trace.attention_mask"]','')
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",
                 suffix=".rdy",dir=BUILD,delete=False) as output:
            path=Path(output.name);output.write(ablated)
        try:
            failed=execute(path,timeout=120)
            self.assertNotEqual(failed.returncode,0,"PAD_MASK_NEGATIVE_CONTROL_FALSE_PASS")
            self.assertIn("RML02_8TOK_MASKED_PARITY_LAYER",failed.stdout+failed.stderr)
        finally:path.unlink(missing_ok=True)

if __name__=="__main__":
    unittest.main()
