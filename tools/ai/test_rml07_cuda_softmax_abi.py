"""Direct CUDA DLL row-softmax F64 forward/backward numerical oracle.

Uses the isolated rml07-softmax CUDA DLL, not the production DLL.
All math uses real CUDA kernels; PyTorch is independent numeric oracle.
Tests float64 rows 1,3,64,129,512,8192 and masked logits; gradient
accumulation is validated (nonzero initial grad buffer).

This test is NOT a complete native-Rudy GPU backward execution proof.
"""
from __future__ import annotations
import ctypes
import math
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
DLL=ROOT/"build/rml07-softmax/Release/rudy_cuda.dll"

class CUDAF64Softmax(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DLL.exists():raise FileNotFoundError(DLL)
        cls.dll=ctypes.CDLL(str(DLL))
        cls.forward=cls.dll.rudy_cuda_softmax_rows_forward_f64
        cls.backward=cls.dll.rudy_cuda_softmax_rows_backward_f64
        ptr=ctypes.POINTER(ctypes.c_double)
        cls.forward.argtypes=(ptr,ptr,ctypes.c_int,ctypes.c_int)
        cls.backward.argtypes=(ptr,ptr,ptr,ctypes.c_int,ctypes.c_int)
        cls.forward.restype=ctypes.c_int
        cls.backward.restype=ctypes.c_int

    def compare(self,rows,cols,masked=False):
        rng=np.random.default_rng(421+rows+cols)
        source=(rng.standard_normal((rows,cols))*2.0).astype(np.float64)
        if masked:
            source[:,-1]=-1.0e9
        x=torch.tensor(source,requires_grad=True,dtype=torch.float64)
        actual=np.empty_like(source)
        p=source.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        dst=actual.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self.assertEqual(self.forward(p,dst,rows,cols),1)
        expected=torch.softmax(x,dim=-1)
        max_abs=float(np.max(np.abs(actual-expected.detach().numpy())))
        self.assertLess(max_abs,1e-12)
        self.assertTrue(np.all(np.isfinite(actual)))
        self.assertTrue(np.allclose(actual.sum(axis=-1),1.0,atol=1e-12))
        incoming=rng.standard_normal((rows,cols)).astype(np.float64)
        external=np.full_like(incoming,.11)
        out_grad=external.copy()
        self.assertEqual(self.backward(
            dst,
            incoming.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            rows,cols),1)
        expected.backward(torch.tensor(incoming,dtype=torch.float64))
        max_grad=float(np.max(np.abs(
            (out_grad-external)-x.grad.detach().numpy())))
        self.assertLess(max_grad,1e-11)
        self.assertTrue(np.allclose(out_grad-external,
            expected.detach().numpy()*(incoming-
            np.sum(incoming*expected.detach().numpy(),axis=1,keepdims=True)),
            atol=1e-11))
        return max_abs,max_grad

    def test_small_irregular_matrix(self):
        self.compare(3,7)
    def test_mmbert_attention_64(self):
        self.compare(64,64)
    def test_mmbert_attention_129_local_mask(self):
        self.compare(129,129,masked=True)
    def test_mmbert_attention_512(self):
        self.compare(2,512)
    def test_large_8192_long_context(self):
        self.compare(1,8192)
    def test_zero_invalid_dimensions(self):
        x=np.zeros((1,1),dtype=np.float64)
        p=x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self.assertEqual(self.forward(p,p,0,1),0)
        self.assertEqual(self.backward(p,p,p,0,1),0)

if __name__=="__main__":
    unittest.main()
