#!/usr/bin/env python3
"""Strict R8-E23 parser tests: false success must never be reported."""
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rudy_r8e23_suite_runner import (classify, sha256_file,
                                    suites_from_binary, parse_timeout_overrides,
                                    parse_phase_markers)

GOOD = (
    ">>> [1/1] RUNNING testNativeLFM3ChatSuite...\n"
    "<<< [1/1] PASSED testNativeLFM3ChatSuite (10.0 ms)\n"
    "Overall Result    : ALL 1 TEST SUITES PASSED SUCCESSFULLY (100% OK)\n"
)

class GateTests(unittest.TestCase):
    def test_full_summary_and_exact_name_required(self):
        self.assertEqual(classify("testNativeLFM3ChatSuite",0,False,GOOD),"PASS")
        self.assertEqual(classify("testNativeLFM3ForwardSuite",0,False,GOOD),"INCOMPLETE")
        self.assertEqual(classify("testNativeLFM3ChatSuite",0,False,GOOD.split("Overall Result")[0]),"INCOMPLETE")
    def test_timeout_takes_precedence_over_partial_pass(self):
        self.assertEqual(classify("testNativeLFM3ChatSuite",None,True,GOOD),"TIMEOUT")
        self.assertEqual(classify("testNativeLFM3ChatSuite",0,True,GOOD),"TIMEOUT")
    def test_process_fail_even_with_pass_text(self):
        self.assertEqual(classify("testNativeLFM3ChatSuite",1,False,GOOD),"FAILED")
    def test_timeout_override_validation(self):
        names=["testNativeInferenceSuite","testNativeLFM3ChatSuite"]
        self.assertEqual(parse_timeout_overrides(
            ["testNativeInferenceSuite=1200"], names),
            {"testNativeInferenceSuite":1200})
        for bad in ("bad=900","testNativeInferenceSuite=-3",
                    "testNativeInferenceSuite=0",
                    "testNativeInferenceSuite=xyz","testNativeInferenceSuite"):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                parse_timeout_overrides([bad], names)
        with self.assertRaises(ValueError):
            parse_timeout_overrides(["testNativeInferenceSuite=100",
                                     "testNativeInferenceSuite=200"], names)

    def test_phase_marker_parser_not_a_pass(self):
        payload=("random output\\n[R8-E23] NativeInference "
                 "stage=30-layer-forward-start cpu_seconds=36.065\\n"
                 "[R8-E23] BitNet R5 stage=high-level-text-start "
                 "cpu_seconds=332.125\\n")
        markers=parse_phase_markers(payload.replace("\\n", "\n"))
        self.assertEqual(len(markers),2)
        self.assertEqual(markers[-1]["stage"],"high-level-text-start")
        self.assertEqual(markers[-1]["process_cpu_seconds"],332.125)

    def test_hash_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"fixture"
            p.write_bytes(b"rudy")
            self.assertEqual(len(sha256_file(p)),64)
            h=sha256_file(p)
            p.write_bytes(b"rudy2")
            self.assertNotEqual(sha256_file(p),h)

if __name__=="__main__":
    unittest.main()
