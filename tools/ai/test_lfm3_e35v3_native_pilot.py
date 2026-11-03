import unittest,importlib.util
from pathlib import Path
p=Path(__file__).with_name("lfm3_e35v3_native_pilot.py")
s=importlib.util.spec_from_file_location("e35_pilot",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class E35PilotTests(unittest.TestCase):
 def test_sampling(self):
  x=m.extract_sample();self.assertEqual(len(x),20)
  self.assertEqual(len({(r["language"],r["category"]) for r in x}),20)
 def test_calculation_dynamic(self):
  x=next(z for z in m.extract_sample() if z["category"]=="calculation" and z["language"]=="id")
  amount=x["expected_behavior"]["expected_amount"]
  self.assertTrue(m.score_objective(x,f"Total Rp{amount}"))
  self.assertFalse(m.score_objective(x,"Total Rp9999999"))
 def test_unicode_exact(self):
  x=next(z for z in m.extract_sample() if z["category"]=="unicode")
  self.assertTrue(m.score_objective(x,x["expected_behavior"]["expected_exact"]))
  self.assertFalse(m.score_objective(x,"Not preserved"))
 def test_other_categories_unscored(self):
  x=next(z for z in m.extract_sample() if z["category"]=="refund")
  self.assertIsNone(m.score_objective(x,"anything"))
if __name__=="__main__":unittest.main()
