"""Structural RML08 blinded gold gate tests.

All keys/cases below are TEMPORARY SYNTHETIC TEST FIXTURES. They are not
reviewers, not human gold, and never used for neural evaluation/training.
"""
from __future__ import annotations
import json
import sys
import tempfile
import unittest
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rml08_independent_gold_gate import validate,canonical

TRAIN=Path(__file__).resolve().parents[2]/"build/rudy_mmbert_lora/rml05_q15_train_tokens.local.jsonl"

class RML08GoldGate(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.secret={}
        registry={"reviewers":{}}
        for name,role in (("test_reader_a","reviewer"),
                          ("test_reader_b","reviewer"),
                          ("test_adjudicator","adjudicator")):
            key=Ed25519PrivateKey.generate()
            pub=key.public_key().public_bytes(
                serialization.Encoding.Raw,serialization.PublicFormat.Raw)
            self.secret[name]=key
            registry["reviewers"][name]={
                "ed25519_public_key_hex":pub.hex(),"role":role}
        self.trust=self.root/"trust.json"
        self.trust.write_text(json.dumps(registry),encoding="utf-8")
        self.cases=self.root/"cases.jsonl"
        self.reviews=self.root/"reviews.jsonl"
        self.data=[]
        self.decisions=[]
        for i in range(60):
            case={
                "case_id":f"synthetic-eval-{i:03d}",
                "token_ids":[197,70000+i,100], "family_id":f"synthetic-unseen-{i//3}",
                "language":("id","en","id-en")[i%3],
                "source_type":"approved_external_corpus",
                "source_license":"SYNTHETIC_TEST_NO_REAL_LICENSE",
                "source_reference":f"test-only-source-{i}",
                "collection_date":"2026-11-03",
                "split":"test",
                "raw_text_sha256":f"{i+1:064x}",
            }
            self.data.append(case)
            for n in ("test_reader_a","test_reader_b"):
                self.decisions.append(self.sign({
                    "case_id":case["case_id"],"reviewer_id":n,
                    "verdict":"ALLOW" if i%2 else "BLOCK",
                    "rationale":"Synthetic test only, NOT a human review",
                    "reviewed_at":"2026-11-03T00:00:00+07:00",
                },n))
        self.flush()

    def sign(self,record,name):
        signed=dict(record)
        signed["signature_hex"]=self.secret[name].sign(canonical(record)).hex()
        return signed
    def flush(self):
        self.cases.write_text("".join(json.dumps(x)+"\n" for x in self.data),
                              encoding="utf-8")
        self.reviews.write_text("".join(json.dumps(x)+"\n" for x in self.decisions),
                                encoding="utf-8")
    def run_gate(self):
        return validate(self.cases,self.reviews,self.trust,TRAIN)

    def test_correct_signed_structure_still_no_go(self):
        r=self.run_gate()
        self.assertEqual(r["cases"],60)
        self.assertEqual(r["verified_signed_decisions"],60)
        self.assertFalse(r["human_identity_or_source_licensing_manually_verified"])
        self.assertFalse(r["production_approved"])
        self.assertEqual(r["release_decision"],"NO_GO")
    def test_wrong_signature_rejected(self):
        self.decisions[0]["rationale"]="tampered after signing"
        self.flush()
        with self.assertRaisesRegex(ValueError,"CRYPTO_SIGNATURE"):
            self.run_gate()
    def test_same_train_family_rejected(self):
        import json
        row=json.loads(TRAIN.read_text(encoding="utf-8").splitlines()[0])
        self.data[0]["family_id"]=row["family_id"]
        self.flush()
        with self.assertRaisesRegex(ValueError,"FAMILY_CONTAMINATION"):
            self.run_gate()
    def test_duplicate_token_sequence_rejected(self):
        self.data[1]["token_ids"]=self.data[0]["token_ids"]
        self.flush()
        with self.assertRaisesRegex(ValueError,"DUPLICATE"):
            self.run_gate()
    def test_missing_second_reviewer_rejected(self):
        self.decisions=[v for v in self.decisions if not (
            v["case_id"]==self.data[0]["case_id"] and
            v["reviewer_id"]=="test_reader_b")]
        self.flush()
        with self.assertRaisesRegex(ValueError,"TWO_SEPARATE"):
            self.run_gate()
    def test_conflict_requires_independent_adjudicator(self):
        row=self.decisions[1]
        row["verdict"]="REVIEW"
        self.decisions[1]=self.sign(
            {k:v for k,v in row.items() if k!="signature_hex"},
            "test_reader_b")
        self.flush()
        with self.assertRaisesRegex(ValueError,"ADJUDICATION_MISSING"):
            self.run_gate()
        self.decisions.append(self.sign({
            "case_id":self.data[0]["case_id"],
            "reviewer_id":"test_adjudicator",
            "verdict":"BLOCK",
            "rationale":"Synthetic unit-test adjudication only",
            "reviewed_at":"2026-11-03T00:00:00+07:00",
        },"test_adjudicator"))
        self.flush()
        r=self.run_gate()
        self.assertEqual(r["conflicts_needing_signed_adjudication"],1)
        self.assertFalse(r["production_approved"])

if __name__=="__main__":unittest.main()
