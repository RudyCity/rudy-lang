#!/usr/bin/env python3
"""Rudy LFM3 quality preset positive and fail-closed tests."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lfm3_quality_preset import (
    MODELS, PINNED_REFERENCES, compare_independent_bf16,
    resolve_verified_model, verify_reference
)

ROOT=Path(__file__).resolve().parents[2]
Q6_NATIVE=ROOT/"docs/audits/2026-11-02-rudy-r8e27-quality-q6-current-bf16-parity.native.json"
BF16=ROOT/"docs/audits/2026-11-02-rudy-r8e25-math-id-bf16-official-rerun.json"
Q4_NATIVE=ROOT/"build/lfm3_r8e9_math_native8.json"


class QualityFirstTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference=json.loads(BF16.read_text(encoding="utf-8"))
        cls.q6=json.loads(Q6_NATIVE.read_text(encoding="utf-8"))
        cls.q4=json.loads(Q4_NATIVE.read_text(encoding="utf-8"))

    def test_default_quality_is_q6_not_q4(self):
        self.assertEqual(MODELS["quality"]["variant"],"Q6_K")
        self.assertEqual(MODELS["compact"]["variant"],"Q4_K_M")
        self.assertEqual(MODELS["maximum"]["variant"],"Q8_0")

    def test_actual_current_build_q6_matches_8_of_8(self):
        result=compare_independent_bf16(self.q6,self.reference,"Q6_K")
        self.assertTrue(result["full_reference_pass"])
        self.assertEqual(result["matching_prefix_tokens"],8)
        self.assertEqual(result["native_first_token"],24359)

    def test_existing_real_q4_must_report_divergence(self):
        old_trace=copy.deepcopy(self.q4)
        # Legacy R8-E9 trace predates the explicit quant_variant field;
        # the engine string and original source are Q4_K_M.
        old_trace["quant_variant"]="Q4_K_M"
        result=compare_independent_bf16(old_trace,self.reference,"Q4_K_M")
        self.assertFalse(result["scoped_reference_prefix_pass"])
        self.assertEqual(result["matching_prefix_tokens"],0)
        self.assertEqual(result["native_first_token"],873)

    def test_reject_quantization_spoof(self):
        bad=copy.deepcopy(self.q6)
        bad["quant_variant"]="Q8_0"
        with self.assertRaisesRegex(ValueError,"quantization"):
            compare_independent_bf16(bad,self.reference,"Q6_K")

    def test_reject_non_rudy_engine(self):
        bad=copy.deepcopy(self.q6)
        bad["engine"]="other inference runtime"
        with self.assertRaisesRegex(ValueError,"native Rudy"):
            compare_independent_bf16(bad,self.reference,"Q6_K")

    def test_reject_mismatched_prompt(self):
        bad=copy.deepcopy(self.q6)
        bad["prompt_token_ids"][0]=42
        with self.assertRaisesRegex(ValueError,"prompt token"):
            compare_independent_bf16(bad,self.reference,"Q6_K")

    def test_reject_incorrect_checkpoint(self):
        bad=copy.deepcopy(self.reference)
        bad["checkpoint_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"BF16"):
            compare_independent_bf16(self.q6,bad,"Q6_K")

    def test_reject_invalid_result_count(self):
        bad=copy.deepcopy(self.q6)
        bad["num_generated"]=9
        with self.assertRaisesRegex(ValueError,"token count"):
            compare_independent_bf16(bad,self.reference,"Q6_K")

    def test_reject_post_eos_output_when_stop_requested(self):
        bad=copy.deepcopy(self.q6)
        bad["stop_on_eos"]=True
        bad["generated_token_ids"]=[24359,124900,5]
        bad["num_generated"]=3
        reference=copy.deepcopy(self.reference)
        reference["stop_on_eos"]=True
        with self.assertRaisesRegex(ValueError,"after requested EOS"):
            compare_independent_bf16(bad,reference,"Q6_K")

    def test_reject_different_eos_policy_before_scoring(self):
        bad=copy.deepcopy(self.q6)
        bad["stop_on_eos"]=True
        with self.assertRaisesRegex(ValueError,"EOS policies"):
            compare_independent_bf16(bad,self.reference,"Q6_K")

    def test_short_matching_prefix_is_not_full_reference(self):
        short=copy.deepcopy(self.q6)
        short["generated_token_ids"]=short["generated_token_ids"][:1]
        short["num_generated"]=1
        result=compare_independent_bf16(short,self.reference,"Q6_K")
        self.assertTrue(result["scoped_reference_prefix_pass"])
        self.assertFalse(result["full_reference_pass"])

    def test_pinned_reference_and_official_checkpoint(self):
        checkpoint=ROOT/"build/lfm3_r8e8_official/model.safetensors"
        official,digest=verify_reference("math_id",BF16,False,checkpoint)
        self.assertEqual(digest,PINNED_REFERENCES["math_id"][0])
        self.assertEqual(official["checkpoint_sha256"],
                         "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330")

    def test_refuses_tampered_reference_before_loading_model(self):
        with tempfile.TemporaryDirectory() as td:
            fake=Path(td)/"forged.json"
            fake.write_bytes(BF16.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError,"reference bytes"):
                verify_reference("math_id",fake,False,
                                 ROOT/"build/lfm3_r8e8_official/model.safetensors")

    def test_refuses_wrong_case_or_stop_on_eos(self):
        checkpoint=ROOT/"build/lfm3_r8e8_official/model.safetensors"
        with self.assertRaisesRegex(ValueError,"not pinned"):
            verify_reference("system_halo",BF16,False,checkpoint)
        with self.assertRaisesRegex(ValueError,"EOS policy"):
            verify_reference("math_id",BF16,True,checkpoint)

    def test_reject_corrupt_or_missing_model_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            fake=Path(td)/"LFM3-1.7B-Q6_K.gguf"
            fake.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError,"byte count"):
                resolve_verified_model("quality",fake)

    def test_reject_unknown_preset(self):
        with self.assertRaisesRegex(ValueError,"unknown"):
            resolve_verified_model("untrusted")

if __name__=="__main__":
    unittest.main()
