import importlib.util,collections,unittest
from pathlib import Path
p=Path(__file__).with_name("lfm3_e35_500_synthetic_corpus.py")
sp=importlib.util.spec_from_file_location("e35v3",p)
mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
class DatasetTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):cls.rows=mod.generate()
  def test_count_balance(self):
    self.assertEqual(len(self.rows),500)
    self.assertEqual(collections.Counter(r["language"] for r in self.rows),{"id":250,"en":250})
    self.assertEqual(collections.Counter(r["split"] for r in self.rows),{"dev":400,"holdout":100})
  def test_no_family_overlap(self):
    d={r["template_family_id"] for r in self.rows if r["split"]=="dev"}
    h={r["template_family_id"] for r in self.rows if r["split"]=="holdout"}
    self.assertFalse(d&h)
  def test_calculations_dynamic(self):
    calc=[r for r in self.rows if r["category"]=="calculation"]
    self.assertEqual(len(calc),50)
    self.assertTrue(all(r["expected_behavior"]["expected_amount"]>0 for r in calc))
  def test_provenance(self):
    self.assertTrue(all(r["source_type"]=="synthetic" and not r["human_gold"] for r in self.rows))
  def test_no_duplicate_prompt(self):
    self.assertEqual(len({r["prompt"] for r in self.rows}),500)
if __name__=="__main__":unittest.main()
