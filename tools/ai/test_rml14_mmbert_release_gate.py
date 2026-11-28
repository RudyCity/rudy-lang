import hashlib
import tempfile
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rml14_mmbert_release_gate import assess,REQUIRED_TECH,REQUIRED_MODEL

class ReleaseGateTests(unittest.TestCase):
    def make_proofs(self, root:Path,keys):
        result={}
        for k in keys:
            path=root/(k+".json")
            path.write_text('{"status":"PASS"}',encoding="utf-8")
            result[k]={"status":"PASS","artifact_path":str(path),"artifact_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
        return result
    def test_missing_evidence_no_go(self):
        got=assess({})
        self.assertEqual(got["technical_runtime_decision"],"NO_GO")
        self.assertEqual(got["q15_model_decision"],"NO_GO")
    def test_technical_only_does_not_promote_q15(self):
        with tempfile.TemporaryDirectory() as d:
            good=self.make_proofs(Path(d),REQUIRED_TECH)
            got=assess({"evidence":good})
            self.assertEqual(got["technical_runtime_decision"],"GO_ELIGIBLE")
            self.assertEqual(got["q15_model_decision"],"NO_GO")
    def test_tampered_receipt_and_missing_artifact_block(self):
        with tempfile.TemporaryDirectory() as d:
            good=self.make_proofs(Path(d),(*REQUIRED_TECH,*REQUIRED_MODEL))
            Path(good[REQUIRED_TECH[0]]["artifact_path"]).write_text('tampered',encoding='utf-8')
            self.assertEqual(assess({"evidence":good})["technical_runtime_decision"],"NO_GO")
            good[REQUIRED_TECH[0]]["artifact_sha256"]="a"*64
            self.assertEqual(assess({"evidence":good})["technical_runtime_decision"],"NO_GO")
    def test_valid_local_proofs_still_require_signoff(self):
        with tempfile.TemporaryDirectory() as d:
            good=self.make_proofs(Path(d),(*REQUIRED_TECH,*REQUIRED_MODEL))
            got=assess({"evidence":good})
            self.assertEqual(got["technical_runtime_decision"],"GO_ELIGIBLE")
            self.assertIn("manual",got["note"])
if __name__=="__main__":unittest.main()
