#!/usr/bin/env python3
"""Offline, independent HF tokenizer oracle for Rudy Lang R8-C native LFM3.

Reads the already-cached official LiquidAI tokenizer.json and parses the
literal token IDs/test inputs from the native C suite. No network, model
download, or native tokenizer invocation. Exit nonzero on any mismatch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

MODEL_SNAPSHOT = (
    Path.home() / ".cache" / "huggingface" / "hub"
    / "models--LiquidAI--LFM3-1.7B" / "snapshots"
    / "ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7" / "tokenizer.json"
)
ARRAY_RE = re.compile(
    r"static\s+const\s+int32_t\s+(EXP_[A-Z0-9_]+)\s*\[\s*\]\s*=\s*\{([^}]*)\};",
    re.DOTALL,
)
CASE_RE = re.compile(
    r'\{\s*"(?P<name>[^"]+)"\s*,\s*"(?P<input>(?:\\.|[^"\\])*)"'
    r"\s*,\s*(?P<arr>EXP_[A-Z0-9_]+)\s*,\s*sizeof\(.*?"
    r"\b(?P<special>true|false)\s*\}",
    re.DOTALL,
)

EXTRA_CASES = {
    "very_long_english": "The quick brown fox. " * 300,
    "indonesian_multiline": "Halo! Saya mau pesan 3 baju.\nAlamat: Jalan Mawar No. 5.\nTerima kasih 🙏",
    "unicode_joiner_emoji": "👩🏽‍💻🤝🏿👨‍👩‍👧‍👦",
    "unicode_combining": "e\u0301 cafe\u0301 nai\u0308ve",
    "arabic_hindi_thai": "مرحبا दुनिया สวัสดี",
    "whitespace_boundary": "\r\n\t   \n \u00a0\u2009",
    "digits_boundary": "999999999 1234567890 123.123.123",
    "tricky_contractions": "I'M we're shouldn't they're IT'S he'd",
    "special_literal": "<|im_start|>user\nHalo!<|im_end|>",
    "non_bmp_cjk": "𠀀𪚥 韓國語 計算機",
}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", type=Path, default=MODEL_SNAPSHOT)
    p.add_argument(
        "--native-test", type=Path, default=Path("tests/test_suite_native_lfm3_tokenizer.c")
    )
    p.add_argument("--output", type=Path, help="Optional JSON report path")
    args = p.parse_args()
    if not args.tokenizer.is_file():
        raise SystemExit(f"Official offline tokenizer.json not found: {args.tokenizer}")
    if not args.native_test.is_file():
        raise SystemExit(f"Native oracle C source not found: {args.native_test}")

    from tokenizers import Tokenizer

    source = args.native_test.read_text(encoding="utf-8")
    arrays = {
        key: [int(v) for v in re.findall(r"-?\d+", contents)]
        for key, contents in ARRAY_RE.findall(source)
    }
    cases = list(CASE_RE.finditer(source))
    if len(cases) != 18:
        raise SystemExit(f"Expected exactly 18 C test oracle cases; found {len(cases)}")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    results = []
    failures = []
    for match in cases:
        name = match.group("name")
        text = json.loads('"' + match.group("input") + '"')
        name_of_array = match.group("arr")
        expected = arrays[name_of_array]
        actual = tokenizer.encode(text, add_special_tokens=False).ids
        ok = expected == actual
        results.append({"name": name, "matched": ok, "token_count": len(actual)})
        if not ok:
            idx = next(
                (i for i, (x, y) in enumerate(zip(expected, actual)) if x != y),
                min(len(expected), len(actual)),
            )
            failures.append(
                {"case": name, "first_mismatch": idx,
                 "expected": expected[max(0, idx - 2):idx + 5],
                 "actual": actual[max(0, idx - 2):idx + 5]}
            )

    extra = {
        name: tokenizer.encode(content, add_special_tokens=False).ids
        for name, content in EXTRA_CASES.items()
    }
    token_file_hash = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    report = {
        "tokenizer_source": str(args.tokenizer),
        "tokenizer_sha256": token_file_hash,
        "native_test_file": str(args.native_test),
        "reference_engine": "HuggingFace tokenizers.Tokenizer.from_file",
        "reference_encode_add_special_tokens": False,
        "native_literal_oracle_count": len(cases),
        "native_literal_oracle_matches": len(cases) - len(failures),
        "cases": results,
        "failures": failures,
        "additional_reference_vectors": extra,
        "limitations": (
            "Checks independent official-HF IDs vs C literals, not arbitrary native C "
            "inputs; additional vectors need native differential runner for parity."
        ),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(
        f"HF official vs C literals: {len(cases)-len(failures)}/{len(cases)} exact, "
        f"additional reference vectors: {len(extra)}"
    )
    print("HF tokenizer SHA-256:", token_file_hash)
    if failures:
        print(json.dumps(failures, indent=2))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
