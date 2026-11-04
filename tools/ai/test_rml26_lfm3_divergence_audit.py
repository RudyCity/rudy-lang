#!/usr/bin/env python3
"""Unit tests for RML26 audit fail-closed behavior (no GPU/GGUF required)."""
import copy
import json
import unittest
from pathlib import Path

from rml26_lfm3_divergence_audit import audit, LOCKED_CASES


ROOT = Path(__file__).resolve().parents[2]


class LockedDivergenceAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracle = json.loads(
            (ROOT/"docs/audits/2026-11-02-rudy-r8e30-12case-official-bf16-first-token.json").read_text(encoding="utf-8-sig"))
        cls.gates = json.loads(
            (ROOT/"docs/audits/2026-11-03-rudy-lfm3-e33f-e35-release-interlock-no-go.json").read_text(encoding="utf-8-sig"))

    def data(self):
        oracle = {r["id"]: r for r in self.oracle["cases"]}
        rows = []
        for quant in ("Q6_K", "Q8_0"):
            for name in sorted(LOCKED_CASES[quant]):
                case = oracle[name]
                top5 = list(case["official_top5_ids"])
                rows.append({
                    "case": name,
                    "quant": quant,
                    "official_top1": case["official_first_id"],
                    "official_top2_margin": case["official_top2_margin"],
                    "native_top1": top5[0],
                    "native_top5_ids": top5,
                    "native_top5_logits": [5.0, 4.5, 4.0, 3.5, 3.0],
                    "official_top1_in_native_top5": True,
                    "official_top5_set_overlap": 5,
                    "match": True,
                    "trace_sha256": "a"*64,
                    "log_sha256": "b"*64,
                })
        return {
            "rows": rows, "all_runs_executed": True, "scope": "locked six cases, not 12case new gate",
            "git_head_initial": "c"*40, "native_win_executable_sha256": "d"*64,
        }

    def test_valid_synthetic_structure_is_diagnostic_not_release(self):
        result = audit(self.data(), self.oracle, self.gates, "e"*64)
        self.assertEqual(len(result["rows"]), 6)
        self.assertEqual(result["release"], "NO_GO")
        self.assertFalse(result["full_12_case_new_gate_run"])

    def test_missing_result_fails(self):
        src = self.data()
        src["rows"].pop()
        with self.assertRaises(ValueError): audit(src, self.oracle, self.gates, "e"*64)

    def test_duplicate_result_fails(self):
        src = self.data()
        src["rows"][-1] = copy.deepcopy(src["rows"][0])
        with self.assertRaises(ValueError): audit(src, self.oracle, self.gates, "e"*64)

    def test_bf16_oracle_identity_tamper_fails(self):
        src = self.data()
        src["rows"][0]["official_top1"] = 999
        with self.assertRaises(ValueError): audit(src, self.oracle, self.gates, "e"*64)

    def test_ranking_overlap_tamper_fails(self):
        src = self.data()
        src["rows"][0]["official_top5_set_overlap"] = 4
        with self.assertRaises(ValueError): audit(src, self.oracle, self.gates, "e"*64)

    def test_locked_threshold_mutation_fails(self):
        gates = copy.deepcopy(self.gates)
        gates["top1_gates"]["Q6_K"]["top1_min_matches"] = 9
        with self.assertRaises(ValueError): audit(self.data(), self.oracle, gates, "e"*64)

    def test_release_gate_mutation_fails(self):
        gates = copy.deepcopy(self.gates)
        gates["status"] = "GO"
        with self.assertRaises(ValueError): audit(self.data(), self.oracle, gates, "e"*64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
