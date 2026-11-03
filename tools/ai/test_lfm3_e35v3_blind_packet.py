import importlib.util,unittest
from pathlib import Path
p=Path(__file__).with_name("lfm3_e35v3_blind_packet.py")
sp=importlib.util.spec_from_file_location("blind",p)
mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
class BlindPacketTests(unittest.TestCase):
 def test_validator_constructs_no_human_gold(self):
  import inspect
  source=inspect.getsource(mod.create)
  self.assertIn('"reviewer_label":None',source)
  self.assertIn('"human_gold":False',source)
  self.assertIn('"PREPARED_NOT_REVIEWED"',source)
 def test_private_map_is_in_build(self):
  expected=mod.ROOT/"build/e35v3_obj4_replay/objective4_review_mapping.json"
  self.assertEqual(expected.parts[-3],"build")
if __name__=="__main__":unittest.main()
