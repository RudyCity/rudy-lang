"""Failure-mode regression for isolated RML10 provenance checks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rml10_mmbert_preflight as guard


class PreflightTests(unittest.TestCase):
    def test_tokenizer_rejects_tampered_asset(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tokenizer.json"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "TOKENIZER_HASH_DRIFT"):
                guard.validate_tokenizer(path)

    def test_tokenizer_rejects_unsupported_schema_even_when_hash_matches(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tokenizer.json"
            path.write_text(json.dumps({"model": {"type": "BPE", "byte_fallback": True, "vocab": {"<pad>": 0, "<eos>": 1, "<bos>": 2}}, "pre_tokenizer": {"type": "Whitespace"}, "normalizer": {}}), encoding="utf-8")
            digest = guard.sha256_file(path)
            with self.assertRaisesRegex(ValueError, "UNSUPPORTED_PRETOKENIZER"):
                guard.validate_tokenizer(path, digest)

    def test_train_only_and_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "train.jsonl"
            path.write_text('{"id":"a","split":"train","token_ids":[2,1]}\n', encoding="utf-8")
            self.assertEqual(guard.validate_train_rows(path, 1)["rows"], 1)
            path.write_text('{"id":"a","split":"train","token_ids":[2,1]}\n{"id":"b","split":"test","token_ids":[2,1]}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "NON_TRAIN_ROW"):
                guard.validate_train_rows(path, 2)
            path.write_text('{"id":"a","split":"train","token_ids":[2,1]}\n{"id":"a","split":"train","token_ids":[2,1]}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "INVALID_OR_DUPLICATE"):
                guard.validate_train_rows(path, 2)

    def test_invalid_token_ids(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.jsonl"
            path.write_text('{"id":"a","split":"train","token_ids":[2,true]}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "INVALID_TOKEN_IDS"):
                guard.validate_train_rows(path, 1)


if __name__ == "__main__":
    unittest.main()
