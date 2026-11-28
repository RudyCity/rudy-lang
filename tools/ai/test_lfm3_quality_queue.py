#!/usr/bin/env python3
"""Rudy quality-first native queue entrypoint argument safety tests."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lfm3_quality_queue import checked_queue_binary, command_for_queue
from lfm3_quality_preset import MODELS


class QualityQueueTests(unittest.TestCase):
    def test_default_quality_model_is_q6(self):
        self.assertEqual(MODELS["quality"]["variant"], "Q6_K")
        self.assertEqual(MODELS["maximum"]["variant"], "Q8_0")
        self.assertEqual(MODELS["compact"]["variant"], "Q4_K_M")

    def test_reject_wrong_executable(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"ollama"
            path.write_text("irrelevant")
            with self.assertRaisesRegex(ValueError, "native Rudy"):
                checked_queue_binary(path)

    def test_reject_missing_binary(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "native Rudy"):
                checked_queue_binary(Path(td)/"rudy_lfm3_queue")

    def test_exact_native_argv_no_shell_interpolation(self):
        argv = command_for_queue(Path("/tmp/rudy_lfm3_queue"),
                                 Path("/tmp/official Q6_K.gguf"), 8)
        self.assertEqual(argv, [
            str(Path("/tmp/rudy_lfm3_queue")), str(Path("/tmp/official Q6_K.gguf")), "8"
        ])

    def test_reject_excessive_tokens(self):
        for n in (0, 9, -1, 99, True):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "1..8"):
                command_for_queue(Path("rudy_lfm3_queue"),Path("test.gguf"),n)

    def test_accept_native_tiny_token_count(self):
        self.assertEqual(command_for_queue(Path("rudy_lfm3_queue"),
                                           Path("Q6.gguf"),1)[-1],"1")


if __name__=="__main__":
    unittest.main()
