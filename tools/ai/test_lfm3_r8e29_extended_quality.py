#!/usr/bin/env python3
"""R8-E29 independent negative tests: ensure six-case quality cannot be spoofed."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lfm3_r8e29_extended_quality import checked_comparison
from lfm3_r8e29_six_case_certify import verify_new_case, verify_old_case
from lfm3_quality_preset import MODELS, ROOT

CURRENT=ROOT/"build/r8e29_quality/quality-traces"
BEFORE=ROOT/"docs/audits"


class R8E29Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream=json.loads((BEFORE/"2026-11-02-rudy-r8e7-upstream-jinja-chat-oracle.json").read_text())
        cls.prompt={r["name"]:r for r in cls.upstream["cases"]}
        cls.native={x:json.loads((CURRENT/f"{x}-rudy-q6-8.json").read_text())
                    for x in ("system_halo","multiline","empty_system")}
        cls.bf16={x:json.loads((BEFORE/f"2026-11-02-rudy-r8e29-official-bf16-{x}8.json").read_text())
                  for x in ("system_halo","multiline","empty_system")}
        cls.stdout={x:(CURRENT/f"{x}-native.log").read_text(errors="replace")
                    for x in ("system_halo","multiline","empty_system")}
        oldp=BEFORE/"2026-11-02-rudy-r8e29-q6-math_id-same-build.json"
        cls.old_evidence=json.loads(oldp.read_text())
        cls.old_native=json.loads(oldp.with_suffix(".native.json").read_text())
        cls.old_bf16=json.loads((BEFORE/"2026-11-02-rudy-r8e25-math-id-bf16-official-rerun.json").read_text())
        cls.old_log=oldp.with_suffix(".rudy.log").read_text(errors="replace")
        cls.sha=cls.old_evidence["first_party_executable_sha256"]
        cls.model_sha=MODELS["quality"]["sha256"]

    def checked(self,case="multiline",native=None,bf16=None,canon=None):
        return checked_comparison(case,native if native is not None else self.native[case],
                                  bf16 if bf16 is not None else self.bf16[case],
                                  canon if canon is not None else self.prompt[case])

    def test_three_real_new_cases_eight_of_eight(self):
        for name in ("system_halo","multiline","empty_system"):
            with self.subTest(case=name):
                row=self.checked(name)
                self.assertEqual(row["matching_prefix"],8)
                self.assertTrue(row["full_8token_parity"])

    def test_real_old_case_eight_of_eight(self):
        row=verify_old_case("math_id",self.old_evidence,self.old_native,self.old_bf16,
                            self.old_log,self.sha,self.model_sha)
        self.assertEqual(row["tokens"],8)

    def test_native_prompt_mismatch_fails(self):
        native=copy.deepcopy(self.native["multiline"])
        native["prompt_token_ids"][2]=1
        with self.assertRaisesRegex(ValueError,"Jinja/tokenizer"):
            self.checked(native=native)

    def test_fake_bf16_output_detected(self):
        bf=copy.deepcopy(self.bf16["multiline"])
        bf["generations"][0]["token_id"]=3
        self.assertFalse(self.checked(bf16=bf)["full_8token_parity"])

    def test_wrong_quant_variant_rejected(self):
        native=copy.deepcopy(self.native["multiline"])
        native["quant_variant"]="Q4_K_M"
        with self.assertRaisesRegex(ValueError,"Q6"):
            self.checked(native=native)

    def test_wrong_thinking_policy_rejected(self):
        native=copy.deepcopy(self.native["system_halo"])
        native["thinking"]=False
        with self.assertRaisesRegex(ValueError,"Jinja/tokenizer"):
            self.checked(case="system_halo",native=native)

    def test_early_eos_not_accepted_as_silent_truncation(self):
        native=copy.deepcopy(self.native["multiline"])
        native["generated_token_ids"]=[124900]
        native["num_generated"]=1
        with self.assertRaisesRegex(ValueError,"exact 8-token"):
            self.checked(native=native)

    def test_new_suite_pass_requires_original_summary(self):
        with self.assertRaisesRegex(ValueError,"suite PASS"):
            verify_new_case("multiline",self.native["multiline"],self.bf16["multiline"],
                            self.prompt["multiline"],"PASS without proper summary")

    def test_new_case_requires_verified_identity(self):
        with self.assertRaisesRegex(ValueError,"case identity"):
            self.checked(case="multiline",native=self.native["system_halo"])

    def test_old_case_invalid_executable_sha(self):
        with self.assertRaisesRegex(ValueError,"wrong model or executable"):
            verify_old_case("math_id",self.old_evidence,self.old_native,self.old_bf16,
                            self.old_log,"0"*64,self.model_sha)

    def test_old_case_invalid_bf16_evidence_sha(self):
        fake=copy.deepcopy(self.old_evidence)
        fake["official_bf16_reference_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"not pinned"):
            verify_old_case("math_id",fake,self.old_native,self.old_bf16,
                            self.old_log,self.sha,self.model_sha)

    def test_old_case_short_trace_is_not_full(self):
        native=copy.deepcopy(self.old_native)
        native["generated_token_ids"]=native["generated_token_ids"][:1]
        native["num_generated"]=1
        with self.assertRaisesRegex(ValueError,"missing or mismatching greedy"):
            verify_old_case("math_id",self.old_evidence,native,self.old_bf16,
                            self.old_log,self.sha,self.model_sha)


if __name__=="__main__":
    unittest.main()
