#!/usr/bin/env python3
"""R8-E30 negative tests: no false first-token/timeout certification."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lfm3_r8e30_customer_partial_audit import audit, audit_group
ROOT=Path(__file__).resolve().parents[2]


class R8E30FirstTokenAuditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracle=json.loads((ROOT/"docs/audits/2026-11-02-rudy-r8e30-12case-official-bf16-first-token.json").read_text("utf-8"))
        cls.logs=[]
        cls.inputs=[]
        for i in range(3):
            p=ROOT/"build/r8e30_queue"
            cls.logs.append((p/f"4case-{i}.log").read_text("utf-8"))
            cls.inputs.append((p/f"4case-{i}.txt").read_text("utf-8"))

    def test_8_real_native_results_six_match_two_different(self):
        r=audit(self.oracle,list(zip(self.logs,self.inputs)))
        self.assertEqual(r["status"],"INCOMPLETE_WITH_EXPLORATORY_DIFFERENCES")
        self.assertEqual((r["completed_cases"],r["verified_first_token_equal"],
                          r["verified_first_token_different"],r["unverified_or_timed_out"]),
                         (8,6,2,4))
        mismatches={x["id"]:x for batch in r["batches"] for x in batch["rows"]
                    if x["status"]=="FIRST_TOKEN_DIFFERENCE"}
        self.assertEqual(set(mismatches),{"id_refund","en_shipping"})
        self.assertEqual(mismatches["id_refund"]["rudy_token_rank_in_bf16_top5"],3)
        self.assertEqual(mismatches["en_shipping"]["rudy_token_rank_in_bf16_top5"],3)

    def test_partial_original_prompt_without_result_not_passed(self):
        g=audit_group(self.oracle["cases"][8:12],2,self.logs[2],self.inputs[2])
        self.assertEqual(g["status"],"INCOMPLETE_NO_EXIT")
        self.assertEqual(g["native_results"],0)
        self.assertTrue(all(x["status"]=="MISSING_NATIVE_RESULT" for x in g["rows"]))

    def test_refuse_forged_prompt_token_id(self):
        altered=copy.deepcopy(self.oracle["cases"][:4])
        altered[0]["official_prompt_token_ids"][1]=99
        with self.assertRaisesRegex(ValueError,"IDs/output"):
            audit_group(altered,0,self.logs[0],self.inputs[0])

    def test_refuse_modified_stdin(self):
        with self.assertRaisesRegex(ValueError,"input source changed"):
            audit_group(self.oracle["cases"][:4],0,self.logs[0],
                        self.inputs[0].replace("Nomor resi","Nomor fake"))

    def test_refuse_duplicate_native_result(self):
        original=self.logs[0]
        duplicate=next(x for x in original.splitlines() if x.startswith("RESULT ordinal=0"))
        with self.assertRaisesRegex(ValueError,"duplicate"):
            audit_group(self.oracle["cases"][:4],0,original+"\n"+duplicate+"\n",self.inputs[0])

    def test_refuse_native_result_with_missing_prompt_ids(self):
        filtered="\n".join(x for x in self.logs[0].splitlines()
                            if not x.startswith("PROMPT_IDS ordinal=0"))+"\n"
        with self.assertRaisesRegex(ValueError,"no original prompt IDs"):
            audit_group(self.oracle["cases"][:4],0,filtered,self.inputs[0])

    def test_refuse_missing_exit_on_completed_results(self):
        changed=self.logs[0].replace("EXIT_OK served=4 model_loads=1","FAKE_EXIT")
        with self.assertRaisesRegex(ValueError,"did not exit successfully"):
            audit_group(self.oracle["cases"][:4],0,changed,self.inputs[0])

    def test_refuse_fake_tenant(self):
        changed=self.logs[0].replace("tenant=tenant_a input_tokens=27","tenant=other input_tokens=27")
        with self.assertRaisesRegex(ValueError,"tenant/IDs/output"):
            audit_group(self.oracle["cases"][:4],0,changed,self.inputs[0])

    def test_refuse_fake_ref_checkpoint_hash(self):
        oracle=copy.deepcopy(self.oracle)
        oracle["official_bf16_sha256_reverified"]="0"*64
        with self.assertRaisesRegex(ValueError,"checkpoint provenance"):
            audit(oracle,list(zip(self.logs,self.inputs)))

    def test_refuse_duplicate_cases(self):
        oracle=copy.deepcopy(self.oracle)
        oracle["cases"][11]["id"]=oracle["cases"][0]["id"]
        with self.assertRaisesRegex(ValueError,"12 independent synthetic"):
            audit(oracle,list(zip(self.logs,self.inputs)))


if __name__=="__main__":
    unittest.main()
