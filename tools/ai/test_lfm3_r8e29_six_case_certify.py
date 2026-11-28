#!/usr/bin/env python3
"""R8-E29 six-case combiner negative tests: no cached PASS laundering."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lfm3_r8e29_six_case_certify import verify_old_case, verify_new_case
from lfm3_quality_preset import ROOT, MODELS

class SixCaseEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bf16=json.loads((ROOT/"docs/audits/2026-11-02-rudy-r8e25-math-id-bf16-official-rerun.json").read_text())
        p=ROOT/"docs/audits/2026-11-02-rudy-r8e29-q6-math_id-same-build.json"
        cls.evidence=json.loads(p.read_text())
        cls.old_native=json.loads(p.with_suffix(".native.json").read_text())
        cls.old_log=p.with_suffix(".rudy.log").read_text()
        cls.exe_sha=cls.evidence["first_party_executable_sha256"]
        cls.model_sha=MODELS["quality"]["sha256"]
        up=json.loads((ROOT/"docs/audits/2026-11-02-rudy-r8e7-upstream-jinja-chat-oracle.json").read_text())
        cls.canonical={c["name"]:c for c in up["cases"]}
        n="multiline"
        cls.new_native=json.loads((ROOT/f"build/r8e29_quality/quality-traces/{n}-rudy-q6-8.json").read_text())
        cls.new_bf16=json.loads((ROOT/f"docs/audits/2026-11-02-rudy-r8e29-official-bf16-{n}8.json").read_text())
        cls.new_log=(ROOT/f"build/r8e29_quality/quality-traces/{n}-native.log").read_text()

    def old(self, evidence=None, native=None, bf16=None, log=None,
            exe_sha=None,model_sha=None):
        return verify_old_case("math_id",
                self.evidence if evidence is None else evidence,
                self.old_native if native is None else native,
                self.bf16 if bf16 is None else bf16,
                self.old_log if log is None else log,
                self.exe_sha if exe_sha is None else exe_sha,
                self.model_sha if model_sha is None else model_sha)

    def new(self, native=None,bf16=None,canonical=None,log=None):
        return verify_new_case("multiline",
                self.new_native if native is None else native,
                self.new_bf16 if bf16 is None else bf16,
                self.canonical["multiline"] if canonical is None else canonical,
                self.new_log if log is None else log)

    def test_original_real_evidence_valid(self):
        self.assertEqual(self.old()["tokens"],8)
        self.assertEqual(self.new()["tokens"],8)

    def test_reject_old_forged_suite_summary(self):
        with self.assertRaisesRegex(ValueError,"suite PASS"):
            self.old(log=self.old_log.replace("PASSED testNativeLFM3OfficialTraceSuite",
                                              "FAILED testNativeLFM3OfficialTraceSuite"))

    def test_reject_old_stale_binary(self):
        with self.assertRaisesRegex(ValueError,"wrong model or executable"):
            self.old(exe_sha="0"*64)

    def test_reject_old_fake_quant(self):
        forged=copy.deepcopy(self.evidence)
        forged["model_variant"]="Q4_K_M"
        with self.assertRaisesRegex(ValueError,"wrong model"):
            self.old(evidence=forged)

    def test_reject_old_first_token_mismatch(self):
        forged=copy.deepcopy(self.old_native)
        forged["generated_token_ids"][0]=873
        with self.assertRaisesRegex(ValueError,"missing or mismatching greedy"):
            self.old(native=forged)

    def test_reject_new_bf16_fake_token(self):
        forged=copy.deepcopy(self.new_bf16)
        forged["generations"][0]["token_id"]=9
        with self.assertRaisesRegex(ValueError,"diverged"):
            self.new(bf16=forged)

    def test_reject_new_prompt_mismatch(self):
        forged=copy.deepcopy(self.new_native)
        forged["prompt_token_ids"][1]=123
        with self.assertRaisesRegex(ValueError,"Jinja/tokenizer"):
            self.new(native=forged)

    def test_reject_new_fake_native_suite_summary(self):
        with self.assertRaisesRegex(ValueError,"suite PASS"):
            self.new(log=self.new_log.replace("PASSED testNativeLFM3OfficialTraceSuite",
                                              "FAILED testNativeLFM3OfficialTraceSuite"))

    def test_reject_new_truncated_trace(self):
        forged=copy.deepcopy(self.new_native)
        forged["generated_token_ids"]=forged["generated_token_ids"][:1]
        forged["num_generated"]=1
        with self.assertRaisesRegex(ValueError,"exact 8-token"):
            self.new(native=forged)

    def test_reject_new_wrong_thinking(self):
        forged=copy.deepcopy(self.new_native)
        forged["thinking"]=False
        with self.assertRaisesRegex(ValueError,"Jinja/tokenizer"):
            self.new(native=forged)

if __name__=="__main__":
    unittest.main()
