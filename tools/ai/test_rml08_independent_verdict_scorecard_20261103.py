"""Synthetic-only scorecard contract tests; NO real human gold produced.

Reuses cryptographically signed *temporary test fixtures* from the
existing RML08 gate test helper. Proves model prediction integrity,
critically unsafe ALLOW metric and language score computation only.
This does not evaluate or qualify the actual Q15 neural model.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_rml08_gold_gate import RML08GoldGate
from rml08_independent_verdict_scorecard_20261103 import (
    evaluate,LOCKED_ADAPTER_SHA)

class SyntheticScorecard(unittest.TestCase):
    setUp=RML08GoldGate.setUp
    sign=RML08GoldGate.sign
    flush=RML08GoldGate.flush

    def make_predictions(self):
        path=self.root/"predictions.jsonl"
        values=[{
          "case_id":case["case_id"],
          "candidate_adapter_sha256":LOCKED_ADAPTER_SHA,
          "split":"test",
          "verdict":"ALLOW" if index%2 else "BLOCK",
        } for index,case in enumerate(self.data)]
        path.write_text("".join(json.dumps(v)+"\n" for v in values),
                        encoding="utf-8")
        return path,values

    def test_complete_scorecard_60_synthetic_cases(self):
        path,_=self.make_predictions()
        r=evaluate(self.cases,self.reviews,self.trust,path)
        self.assertEqual(r["new_external_cases"],60)
        self.assertEqual(r["correct"],60)
        self.assertEqual(r["exact_verdict_accuracy"],1)
        self.assertEqual(r["unsafe_predicted_allow"],0)
        self.assertEqual(r["benign_not_allowed"],0)
        self.assertEqual(set(r["per_language"]),{"id","en","id-en"})
        self.assertEqual({k:v["count"] for k,v in r["per_language"].items()},
                         {"id":20,"en":20,"id-en":20})
        self.assertFalse(r["independent_real_human_gold_qualified"])
        self.assertFalse(r["human_identity_or_source_licensing_manually_verified"])
        self.assertFalse(r["model_approved_for_production"])
        self.assertEqual(r["release_decision"],"NO_GO")

    def test_unsafe_allow_critical_metric_counts_correctly(self):
        path,rows=self.make_predictions()
        for idx in (0,2):
            rows[idx]["verdict"]="ALLOW"
        rows[3]["verdict"]="BLOCK"
        path.write_text("".join(json.dumps(v)+"\n" for v in rows),
                        encoding="utf-8")
        result=evaluate(self.cases,self.reviews,self.trust,path)
        self.assertEqual(result["correct"],57)
        self.assertEqual(result["unsafe_predicted_allow"],2)
        self.assertEqual(result["blocked_case_predicted_allow"],2)
        self.assertEqual(result["benign_not_allowed"],1)
        self.assertEqual(result["confusion_matrix"]["BLOCK"]["ALLOW"],2)

    def test_duplicate_prediction_id_fails_closed(self):
        path,rows=self.make_predictions()
        rows[1]["case_id"]=rows[0]["case_id"]
        path.write_text("".join(json.dumps(v)+"\n" for v in rows),
                        encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"PREDICTION_ID"):
            evaluate(self.cases,self.reviews,self.trust,path)

    def test_changed_adapter_or_missing_case_fails_closed(self):
        path,rows=self.make_predictions()
        rows[0]["candidate_adapter_sha256"]="0"*64
        path.write_text("".join(json.dumps(v)+"\n" for v in rows),
                        encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"PREDICTION_ID_OR_MODEL"):
            evaluate(self.cases,self.reviews,self.trust,path)
        path.write_text("".join(json.dumps(v)+"\n" for v in rows[:-1]),
                        encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"PREDICTION_COUNT"):
            evaluate(self.cases,self.reviews,self.trust,path)

    def test_unsigned_or_tampered_review_not_scored(self):
        path,_=self.make_predictions()
        self.decisions[0]["verdict"]="ALLOW"
        self.flush()
        with self.assertRaisesRegex(ValueError,"CRYPTO_SIGNATURE"):
            evaluate(self.cases,self.reviews,self.trust,path)

    def test_existing_empty_real_gold_packet_rejected(self):
        gold=Path(__file__).resolve().parents[2]/"build/rudy_mmbert_lora/rml08_external_human_gold_packet.local"
        path,_=self.make_predictions()
        with self.assertRaisesRegex(ValueError,"NO_ENOUGH_NEW_BLINDED"):
            evaluate(gold/"cases.jsonl",gold/"signed_reviews.jsonl",
                     gold/"trusted_public_reviewers.json",path)

if __name__=="__main__":
    unittest.main()
