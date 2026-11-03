#!/usr/bin/env python3
"""Regression tests for post-hoc E33-F evidence integrity."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
src = ROOT / "tools/ai/lfm3_e33f_paired_diagnostic.py"
spec = importlib.util.spec_from_file_location("paired_diag", src)
diag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)


class PairedDiagnosticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q6 = json.loads(diag.Q6_DEFAULT.read_text(encoding="utf-8"))
        cls.q8 = json.loads(diag.Q8_DEFAULT.read_text(encoding="utf-8"))

    def test_actual_paired_results(self):
        result = diag.summarize(self.q6, self.q8)
        self.assertEqual(result["top1"]["paired_contingency"],
                         {"both_match": 8, "q6_only": 1, "q8_only": 1, "neither": 2})
        self.assertEqual(result["top1"]["net_q8_improvement_in_cases"], 0)
        self.assertEqual(result["top5"]["bf16_top1_in_both_quant_top5"], 12)
        self.assertEqual(result["original_e33f_status"]["production"], "NO_GO")

    def test_bf16_reference_change_rejected(self):
        fake = json.loads(json.dumps(self.q8))
        fake["rows"][0]["official_top2_margin"] += 0.01
        with self.assertRaisesRegex(ValueError, "BF16 reference mismatch"):
            diag.summarize(self.q6, fake)

    def test_threshold_tamper_rejected(self):
        fake = json.loads(json.dumps(self.q6))
        fake["predeclared_gates"]["top1_min_matches"] = 9
        with self.assertRaisesRegex(ValueError, "predeclared gate changed"):
            diag.summarize(fake, self.q8)

    def test_summary_tamper_rejected(self):
        fake = json.loads(json.dumps(self.q6))
        fake["metrics"]["top1_matches"] = 10
        with self.assertRaisesRegex(ValueError, "recorded aggregate mismatch"):
            diag.summarize(fake, self.q8)

    def test_invalid_top5_rejected(self):
        fake = json.loads(json.dumps(self.q6))
        fake["rows"][0]["native_top5"][4] = fake["rows"][0]["native_top5"][0]
        with self.assertRaisesRegex(ValueError, "missing/duplicate top5"):
            diag.summarize(fake, self.q8)

    def test_wilson(self):
        low, high = diag.wilson_95(9, 12)
        self.assertLess(low, 0.75)
        self.assertGreater(high, 0.75)
        self.assertEqual(diag.wilson_95(0, 1)[0], 0)
        with self.assertRaises(ValueError):
            diag.wilson_95(3, 2)


if __name__ == "__main__":
    unittest.main()
