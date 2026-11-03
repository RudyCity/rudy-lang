import importlib.util,unittest,json
from pathlib import Path
p=Path(__file__).with_name("lfm3_quality_release_interlock.py")
sp=importlib.util.spec_from_file_location("release_interlock",p)
m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
class ReleaseInterlockTests(unittest.TestCase):
 def test_current_no_go(self):
  result=m.decide()
  self.assertEqual(result["status"],"NO_GO")
  self.assertFalse(result["production_eligible"])
  self.assertEqual(result["top1_gates"]["Q6_K"]["matches"],9)
  self.assertEqual(result["top1_gates"]["Q8_0"]["matches"],9)
  self.assertEqual(result["e35_objective4"]["human_reviewer_count"],0)
 def test_evidence_kind(self):
  result=m.decide()
  self.assertEqual(result["quality_evidence_kind"],"SYNTHETIC_DIAGNOSTIC")
  self.assertFalse(result["independent_human_gold_verified"])
if __name__=="__main__":unittest.main()
