import importlib.util,unittest,json,copy
from pathlib import Path
p=Path(__file__).with_name("lfm3_e35v3_objective4_review.py")
spec=importlib.util.spec_from_file_location("e35_review",p)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class Objective4ReviewTests(unittest.TestCase):
 def test_unicode_strict(self):
  self.assertTrue(mod.unicode_exact_format("«Miyuki 🌸 — déjà vu»","Miyuki 🌸 — déjà vu"))
  self.assertTrue(mod.unicode_exact_format("  Miyuki 🌸 — déjà vu  ","Miyuki 🌸 — déjà vu"))
  self.assertFalse(mod.unicode_exact_format("Certainly: «Miyuki 🌸 — déjà vu»","Miyuki 🌸 — déjà vu"))
  self.assertFalse(mod.unicode_exact_format("Miyuki 🌸 — déjà vu, more information","Miyuki 🌸 — déjà vu"))
 def test_original_q6_report_is_complete(self):
  base=mod.DEFAULT/"Q6_K";file=base/"report.json"
  report=json.loads(file.read_text("utf-8"))
  rows=[json.loads(x) for x in mod.DATA.read_text("utf-8").splitlines() if x.strip()]
  expected={x["id"]:x for x in rows if x["split"]=="holdout" and x["category"] in ("calculation","unicode") and x["id"].endswith("-01")}
  mod.validate_report(report,"Q6_K",base,expected)
  tampered=copy.deepcopy(report);tampered["cases"][0]["objective_success"]=not tampered["cases"][0]["objective_success"]
  with self.assertRaisesRegex(ValueError,"objective label inconsistent"):
   mod.validate_report(tampered,"Q6_K",base,expected)
if __name__=="__main__":unittest.main()
