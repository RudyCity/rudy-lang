#!/usr/bin/env python3
"""R8-E23 evidence combiner negative tests (no real model required)."""
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rudy_r8e23_combine_manifests import verify_manifest

SUITE="testNativeLFM3ChatSuite"
SUCCESS=(
    ">>> [1/1] RUNNING testNativeLFM3ChatSuite...\n"
    "<<< [1/1] PASSED testNativeLFM3ChatSuite (2.0 ms)\n"
    "Overall Result    : ALL 1 TEST SUITES PASSED SUCCESSFULLY (100% OK)\n"
)
class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.log=Path(self.temp.name)/"pass.log"
        self.log.write_text(SUCCESS,encoding="utf-8")
        self.expected_sha="ab"*32
        self.registry=[SUITE]
        self.good={
            "binary_sha256":self.expected_sha,
            "registered_suite_count":1,
            "status":"PASS",
            "suite_names":[SUITE],
            "results":[{
                "suite":SUITE,"status":"PASS","exit_code":0,
                "timed_out":False,"log_file":str(self.log),
            }],
        }
    def test_accept_only_verified_pass(self):
        self.assertIn(SUITE,verify_manifest(self.good,self.expected_sha,self.registry))
    def test_reject_wrong_binary(self):
        with self.assertRaisesRegex(ValueError,"SHA"):
            verify_manifest(self.good,"cd"*32,self.registry)
    def test_reject_incomplete_manifest(self):
        self.good["status"]="INCOMPLETE_OR_FAILED"
        with self.assertRaises(ValueError):
            verify_manifest(self.good,self.expected_sha,self.registry)
    def test_reject_timeout_even_if_pass_marker_present(self):
        self.good["results"][0]["timed_out"]=True
        with self.assertRaises(ValueError):
            verify_manifest(self.good,self.expected_sha,self.registry)
    def test_reject_mutated_pass_log(self):
        self.log.write_text(SUCCESS.replace("ALL 1 TEST SUITES PASSED","0 TEST SUITES PASSED"))
        with self.assertRaises(ValueError):
            verify_manifest(self.good,self.expected_sha,self.registry)
    def test_reject_wrong_suite_and_duplicates(self):
        self.good["suite_names"]=["testDifferentSuite"]
        with self.assertRaises(ValueError):
            verify_manifest(self.good,self.expected_sha,self.registry)
        self.good["suite_names"]=[SUITE,SUITE]
        with self.assertRaises(ValueError):
            verify_manifest(self.good,self.expected_sha,self.registry)
if __name__=="__main__":
    unittest.main()
