import importlib.util,unittest
from pathlib import Path
p=Path(__file__).with_name("lfm3_e35v3_objective4_native.py")
sp=importlib.util.spec_from_file_location("e35_obj4",p)
mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
class Objective4Test(unittest.TestCase):
 def test_objective4_fixed_balanced(self):
  rows=mod.selected()
  self.assertEqual(len(rows),4)
  self.assertEqual({(x["language"],x["category"]) for x in rows},
    {("id","calculation"),("en","calculation"),("id","unicode"),("en","unicode")})
 def test_objective_scores(self):
  rows=mod.selected()
  for row in rows:
   if row["category"]=="unicode":
    self.assertTrue(mod.score_objective(row,row["expected_behavior"]["expected_exact"]))
    self.assertFalse(mod.score_objective(row,"wrong"))
   else:
    amount=row["expected_behavior"]["expected_amount"]
    marker=("Rp" if row["language"]=="id" else "USD ")
    self.assertTrue(mod.score_objective(row,marker+str(amount)))
    self.assertFalse(mod.score_objective(row,"Unknown total"))
if __name__=="__main__":unittest.main()
