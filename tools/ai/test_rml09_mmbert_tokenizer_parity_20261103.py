"""Independent mmBERT fast-tokenizer official ID regression (TRAIN only).

Checks that pinned original MetaSpace/Gemma2 BPE model from Cika and all
432 Q15 TRAIN record token sequences are exact against the Rust tokenizer
backend. No native Rudy tokenizer implementation is falsely claimed.
"""
from __future__ import annotations
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import rml09_mmbert_tokenizer_parity_20261103 as tok
from rudy_mmbert_checkpoint_contract import checksum

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/"build/rudy_mmbert_lora/rml09_mmbert_tokenizer_432_parity_20261103.local.json"

class TokenizerParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not REPORT.exists():raise FileNotFoundError(REPORT)
        cls.locked=json.loads(REPORT.read_text(encoding="utf-8"))

    def test_432_actual_train_only_strings_match_official_tokenizer_ids(self):
        real=tok.verify()
        self.assertEqual(real,self.locked)
        self.assertEqual(real["cases_compared"],432)
        self.assertEqual(real["token_id_sequences_exact_matches"],432)
        self.assertEqual(real["token_id_mismatches"],0)
        self.assertEqual(real["minimum_tokens"],9)
        self.assertEqual(real["maximum_tokens"],50)
        self.assertEqual(real["tokenizer_sha256"],checksum(tok.TOKENIZER))
        self.assertFalse(real["rudy_native_tokenizer_implemented"])
        self.assertEqual(real["release_decision"],"NO_GO")

    def test_native_generic_gpt2_bpe_not_assumed_compatible(self):
        architecture=self.locked["architecture"]
        self.assertEqual(architecture["model_type"],"BPE")
        self.assertEqual(architecture["pretokenizer_type"],"Metaspace")
        self.assertEqual(architecture["normalizer_space_replacement"],"▁")
        self.assertTrue(architecture["byte_fallback"])
        self.assertEqual(
            (architecture["bos_id"],architecture["eos_id"],architecture["pad_id"]),
            (2,1,0))

    def test_modified_expected_tokenizer_fingerprint_must_fail(self):
        with patch.object(tok,"PIN","0"*64):
            with self.assertRaisesRegex(ValueError,"TOKENIZER_HASH_DRIFT"):
                tok.verify()

    def test_tokenizer_oracle_does_not_qualify_model(self):
        self.assertFalse(self.locked["production_approved"])
        self.assertEqual(self.locked["reference_engine"],
              "offline Rust Hugging Face Tokenizers, accessed through Python")
        self.assertEqual(self.locked["source_contexts"],
              {"info":108,"direct":108,"quote":108,"forward":108})

if __name__=="__main__":
    unittest.main()
