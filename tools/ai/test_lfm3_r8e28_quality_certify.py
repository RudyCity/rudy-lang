#!/usr/bin/env python3
"""R8-E28 independent three-case certificate negative controls."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lfm3_r8e28_quality_certify import CASES, validate_one
from lfm3_quality_preset import ROOT, MODELS


class QualityCertifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        name, source, eos, n = CASES["math_id"]
        base = ROOT / name
        cls.evidence = json.loads(base.read_text(encoding="utf-8"))
        cls.native = json.loads(base.with_suffix(".native.json").read_text(encoding="utf-8"))
        cls.reference = json.loads((ROOT / source).read_text(encoding="utf-8"))
        cls.log = base.with_suffix(".rudy.log").read_text(encoding="utf-8")
        cls.binary_sha = cls.evidence["first_party_executable_sha256"]
        cls.model_sha = MODELS["quality"]["sha256"]

    def validate(self, evidence=None, native=None, reference=None, log=None,
                 sha=None, model_sha=None, tokens=8):
        return validate_one("math_id", evidence if evidence is not None else self.evidence,
                            native if native is not None else self.native,
                            reference if reference is not None else self.reference,
                            sha if sha is not None else self.binary_sha,
                            model_sha if model_sha is not None else self.model_sha,
                            log if log is not None else self.log, tokens)

    def test_real_rudy_math_eight_tokens_pass(self):
        self.assertEqual(self.validate()["tokens"],8)

    def test_reject_wrong_executable_sha(self):
        with self.assertRaisesRegex(ValueError,"binary SHA"):
            self.validate(sha="0"*64)

    def test_reject_wrong_model_sha(self):
        with self.assertRaisesRegex(ValueError,"GGUF SHA"):
            self.validate(model_sha="0"*64)

    def test_reject_tampered_native_token(self):
        bad=copy.deepcopy(self.native)
        bad["generated_token_ids"][0]=873
        with self.assertRaisesRegex(ValueError,"full original BF16"):
            self.validate(native=bad)

    def test_reject_tampered_prompt(self):
        bad=copy.deepcopy(self.native)
        bad["prompt_token_ids"][1]=1
        with self.assertRaisesRegex(ValueError,"prompt token"):
            self.validate(native=bad)

    def test_reject_false_success_marker(self):
        with self.assertRaisesRegex(ValueError,"PASS evidence"):
            self.validate(log=self.log.replace("PASSED testNativeLFM3OfficialTraceSuite",
                                                "FAILED testNativeLFM3OfficialTraceSuite"))

    def test_reject_nonzero_exit(self):
        bad=copy.deepcopy(self.evidence)
        bad["rudy_exit_code"]=1
        with self.assertRaisesRegex(ValueError,"not marked successful"):
            self.validate(evidence=bad)

    def test_reject_wrong_quant_variant(self):
        bad=copy.deepcopy(self.evidence)
        bad["model_variant"]="Q4_K_M"
        with self.assertRaisesRegex(ValueError,"not original Q6"):
            self.validate(evidence=bad)

    def test_reject_shorter_than_official_eight_token_trace(self):
        bad=copy.deepcopy(self.native)
        bad["generated_token_ids"]=bad["generated_token_ids"][:3]
        bad["num_generated"]=3
        with self.assertRaisesRegex(ValueError,"full original BF16"):
            self.validate(native=bad)

    def test_reject_unsupported_reference_case(self):
        with self.assertRaisesRegex(ValueError,"not pinned"):
            validate_one("unaudited",self.evidence,self.native,
                         self.reference,self.binary_sha,self.model_sha,self.log,8)

    def test_reject_wrong_eos(self):
        bad=copy.deepcopy(self.native)
        bad["stop_on_eos"]=True
        with self.assertRaisesRegex(ValueError,"stop-on-EOS"):
            self.validate(native=bad)


if __name__=="__main__":
    unittest.main()
