#!/usr/bin/env python3
"""R8-E25 quality matrix's strict negative controls."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rudy_r8e25_bf16_quality_matrix import evaluate_case

ROOT = Path(__file__).resolve().parents[2]


class IndependentBF16QualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bf = json.loads((ROOT / "docs/audits/2026-11-02-rudy-r8e25-hi-stop-eos-bf16-rerun.json").read_text())
        cls.native = json.loads((ROOT / "build/lfm3_r8e8_native_trace32.json").read_text())
        cls.math_bf = json.loads((ROOT / "docs/audits/2026-11-02-rudy-r8e25-math-id-bf16-official-rerun.json").read_text())
        cls.math_native = json.loads((ROOT / "build/lfm3_r8e9_math_native8.json").read_text())

    def test_eos_is_included_and_post_eos_excluded(self):
        row = evaluate_case("hi", self.bf, self.native, True)
        self.assertEqual(row["status"], "EOS_PREFIX_PARITY_PASS")
        self.assertEqual(row["matching_prefix_tokens"], 10)
        self.assertEqual(row["official_eos_index"], 9)
        self.assertEqual(row["native_post_eos_tokens_not_counted"], 22)

    def test_first_token_mismatch_is_not_pass(self):
        row = evaluate_case("math", self.math_bf, self.math_native, False)
        self.assertEqual(row["status"], "FIRST_TOKEN_DIVERGENCE")
        self.assertEqual(row["matching_prefix_tokens"], 0)
        self.assertFalse(row["is_official_bf16_equal_on_checked_prefix"])

    def test_reject_prompt_mismatch(self):
        native = copy.deepcopy(self.native)
        native["prompt_token_ids"][0] = 5
        with self.assertRaisesRegex(ValueError, "prompt"):
            evaluate_case("bad", self.bf, native, True)

    def test_reject_altered_official_sha(self):
        official = copy.deepcopy(self.bf)
        official["checkpoint_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "lineage"):
            evaluate_case("bad", official, self.native, True)

    def test_reject_false_prefix_claim(self):
        official = copy.deepcopy(self.bf)
        official["native_comparison"]["common_prefix_token_count"] = 32
        with self.assertRaisesRegex(ValueError, "prefix"):
            evaluate_case("bad", official, self.native, True)

    def test_reject_missing_or_misplaced_eos(self):
        official = copy.deepcopy(self.bf)
        official["generations"][-1]["token_id"] = 1
        official["native_comparison"]["official_generated_token_ids"][-1] = 1
        official["native_comparison"]["common_prefix_token_count"] = 9
        with self.assertRaisesRegex(ValueError, "EOS"):
            evaluate_case("bad", official, self.native, True)

    def test_reject_nonfinite_logits(self):
        official = copy.deepcopy(self.bf)
        official["generations"][0]["best_logit"] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            evaluate_case("bad", official, self.native, True)

    def test_reject_native_without_firstparty_engine(self):
        native = copy.deepcopy(self.native)
        native["engine"] = "third-party-only"
        with self.assertRaisesRegex(ValueError, "first-party"):
            evaluate_case("bad", self.bf, native, True)

    def test_reject_native_sequence_count_mismatch(self):
        native = copy.deepcopy(self.native)
        native["num_generated"] = 33
        with self.assertRaisesRegex(ValueError, "count"):
            evaluate_case("bad", self.bf, native, True)


if __name__ == "__main__":
    unittest.main()
