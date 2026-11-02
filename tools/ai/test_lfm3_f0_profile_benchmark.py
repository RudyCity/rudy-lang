#!/usr/bin/env python3
"""F0 benchmark parser unit tests; no GGUF weights or runtime are required."""
import unittest

from lfm3_f0_profile_benchmark import parse_phases, percentile


GOOD = """[LFM3_PROFILE_V1] section=tokenizer_load duration_ms=81.1
[LFM3_PROFILE_V1] section=model_bind duration_ms=660.4
[LFM3_PROFILE_V1] section=session_init duration_ms=2.0
[LFM3_PROFILE_V1] section=generation prompt_tokens=12 generated_tokens=8 prefill_ms=9350.2 sample_ms=1900.0 decode_ms=6250.0
[LFM3_PROFILE_V1] section=chat_e2e duration_ms=17580.0
Overall Result    : ALL 1 TEST SUITES PASSED SUCCESSFULLY (100% OK)
"""


class F0ParserTests(unittest.TestCase):
    def test_valid_output(self):
        data = parse_phases(GOOD, 8)
        self.assertEqual(data["generation"]["prompt_tokens"], 12)
        self.assertEqual(data["generation"]["generated_tokens"], 8)
        self.assertAlmostEqual(data["generation"]["prefill_ms"], 9350.2)

    def test_duplicate_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_phases(GOOD + GOOD, 8)

    def test_wrong_token_count_rejected(self):
        with self.assertRaisesRegex(ValueError, "Generated token count"):
            parse_phases(GOOD, 32)

    def test_missing_phase_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            parse_phases(GOOD.replace("section=model_bind", "section=some_other"), 8)

    def test_failure_marker_rejected(self):
        with self.assertRaisesRegex(ValueError, "success marker"):
            parse_phases(GOOD.replace("SUITES PASSED", "SUITES FAILED"), 8)

    def test_inconsistent_phase_timing_rejected(self):
        bad = GOOD.replace("duration_ms=17580.0", "duration_ms=2.0")
        with self.assertRaisesRegex(ValueError, "exceed"):
            parse_phases(bad, 8)

    def test_percentile(self):
        self.assertEqual(percentile([7.0], .95), 7.0)
        self.assertAlmostEqual(percentile([1.0, 3.0, 5.0], .5), 3.0)


if __name__ == "__main__":
    unittest.main()
