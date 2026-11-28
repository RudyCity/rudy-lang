import unittest

from lfm3_r8e31_prefill_benchmark import parse_phase_samples, percentile


class R8E31PrefillBenchmarkTests(unittest.TestCase):
    def test_parse_phase_samples(self):
        text = (
            "noise\n"
            "[LFM3_PROFILE_V1] section=generation prompt_tokens=19 "
            "generated_tokens=1 prefill_ms=10.250 sample_ms=1.500 decode_ms=2.750\n"
            "[LFM3_PROFILE_V1] section=generation prompt_tokens=19 "
            "generated_tokens=1 prefill_ms=9.750 sample_ms=1.250 decode_ms=2.500\n"
        )
        rows = parse_phase_samples(text)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["prompt_tokens"], 19)
        self.assertEqual(rows[1]["prefill_ms"], 9.75)

    def test_percentile_linear(self):
        self.assertEqual(percentile([1.0], 0.95), 1.0)
        self.assertAlmostEqual(percentile([1.0, 2.0, 3.0, 4.0], 0.5), 2.5)
        self.assertAlmostEqual(percentile([1.0, 2.0, 3.0, 4.0], 0.95), 3.85)

    def test_percentile_rejects_empty(self):
        with self.assertRaises(ValueError):
            percentile([], 0.95)


if __name__ == "__main__":
    unittest.main()
