from __future__ import annotations
import importlib.util
import unittest
from pathlib import Path
import numpy as np

p=Path(__file__).with_name("lfm3_e33f2_compare.py")
spec=importlib.util.spec_from_file_location("e33f2_compare",p)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class FullVocabComparatorTests(unittest.TestCase):
    def test_self_identity(self):
        a=np.zeros(mod.N,dtype=float)
        a[41]=7.;a[14]=6.
        r=mod.metrics(a,a.copy())
        self.assertEqual(r["top1_ref"],41)
        self.assertTrue(r["top1_match"])
        self.assertAlmostEqual(r["kl_ref_candidate_nats"],0.,places=10)
        self.assertAlmostEqual(r["tv_distance"],0.,places=10)
    def test_rank_flip(self):
        a=np.zeros(mod.N,dtype=float);a[100]=9.;a[101]=8.95
        b=a.copy();b[100]=8.9;b[101]=9.
        r=mod.metrics(a,b)
        self.assertFalse(r["top1_match"])
        self.assertGreater(r["tv_distance"],0)
        self.assertGreater(r["kl_ref_candidate_nats"],0)
    def test_constant_logit_shift(self):
        a=np.zeros(mod.N,dtype=float);a[42]=5.
        b=a+3.5
        r=mod.metrics(a,b)
        self.assertAlmostEqual(r["kl_ref_candidate_nats"],0,places=9)
        self.assertAlmostEqual(r["tv_distance"],0,places=9)
        self.assertGreater(r["max_abs_logit_error"],3)
    def test_bad_shape(self):
        with self.assertRaisesRegex(ValueError,"vocabulary"):
            mod.metrics(np.zeros(2),np.zeros(2))
    def test_bf16_torch_topk_tie_not_numpy_argmax(self):
        a=np.zeros(mod.N,dtype=float);a[49]=7.;a[1798]=7.
        self.assertEqual(int(np.argmax(a)),49)
        reported,ties=mod.reported_top1_and_exact_ties(a,[1798,49,23,25,27])
        self.assertEqual(reported,1798)
        self.assertEqual(ties,[49,1798])
    def test_false_topk_top1_rejected(self):
        a=np.zeros(mod.N,dtype=float);a[49]=7.
        with self.assertRaisesRegex(ValueError,"maximum logits"):
            mod.reported_top1_and_exact_ties(a,[1798,49,23,25,27])
    def test_bad_sha(self):
        with self.assertRaises((ValueError,FileNotFoundError)):
            mod.checked("nonexistent.f32","a"*64)
if __name__=="__main__":unittest.main()
