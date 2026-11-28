#!/usr/bin/env python3
"""Negative controls for Rudy native Q6/Q8 first-token precision evidence."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lfm3_r8e30_quant_precision_audit import strict_pair
ROOT=Path(__file__).resolve().parents[2]


class R8E30QuantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.official=json.loads((ROOT/"docs/audits/2026-11-02-rudy-r8e30-12case-official-bf16-first-token.json").read_text("utf-8"))
        cls.q6=json.loads((ROOT/"docs/audits/2026-11-02-rudy-r8e30-customer-12case-local-partial-quality-audit.json").read_text("utf-8"))
        cls.inp=(ROOT/"build/r8e30_queue/q8-two-divergences.txt").read_text("utf-8")
        cls.log=(ROOT/"build/r8e30_queue/q8-two-divergences.log").read_text("utf-8")

    def run_case(self,oracle=None,q6=None,inp=None,log=None):
        return strict_pair(
            self.official if oracle is None else oracle,
            self.q6 if q6 is None else q6,
            self.inp if inp is None else inp,
            self.log if log is None else log)

    def test_real_original_gguf_results_preserve_one_divergence(self):
        rows=self.run_case()
        self.assertEqual(len(rows),2)
        self.assertTrue(rows[0]["Q8_matches_BF16"])
        self.assertFalse(rows[1]["Q8_matches_BF16"])

    def test_reject_modified_native_stdin(self):
        with self.assertRaisesRegex(ValueError,"stdin differs"):
            self.run_case(inp=self.inp.replace("Barang yang datang rusak", "Barang yang datang bagus"))

    def test_reject_fake_exit(self):
        with self.assertRaisesRegex(ValueError,"did not finish normally"):
            self.run_case(log=self.log.replace("EXIT_OK served=2 model_loads=1","FAKE_EXIT"))

    def test_reject_missing_native_result(self):
        lines=self.log.splitlines()
        edited="\n".join(l for l in lines if not l.startswith("RESULT ordinal=1"))+"\n"
        with self.assertRaisesRegex(ValueError,"missing/duplicate"):
            self.run_case(log=edited)

    def test_reject_mismatched_original_prompt_ids(self):
        oracle=copy.deepcopy(self.official)
        oracle["cases"][1]["official_prompt_token_ids"][1]=999
        with self.assertRaisesRegex(ValueError,"token IDs"):
            self.run_case(oracle=oracle)

    def test_reject_forged_tenant(self):
        edited=self.log.replace("tenant=tenant_a input_tokens=29","tenant=wrong input_tokens=29")
        with self.assertRaisesRegex(ValueError,"tenant"):
            self.run_case(log=edited)

    def test_reject_stale_q6_evidence(self):
        q6=copy.deepcopy(self.q6)
        for group in q6["batches"]:
            group["rows"]=[row for row in group["rows"] if row["id"]!="en_shipping"]
        with self.assertRaisesRegex(ValueError,"Q6 differences"):
            self.run_case(q6=q6)


if __name__=="__main__":
    unittest.main()
