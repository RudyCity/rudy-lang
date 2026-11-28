"""RML10 preflight: immutable, fail-closed mmBERT training provenance guard.

This audit does not perform model training or claim native tokenizer parity.
Outputs are placed under ignored build/ only. No mutations to model assets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_TOKENIZER = "1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a"
DEFAULT_TOKENIZER = Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/tokenizer/tokenizer.json")
REQUIRED_ARCH = {"type": "BPE", "byte_fallback": True}
MAX_TOKENIZER_BYTES = 64 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_tokenizer(path: Path, expected_hash: str = EXPECTED_TOKENIZER) -> dict:
    if not path.is_file():
        raise ValueError("TOKENIZER_NOT_FOUND")
    size = path.stat().st_size
    if not 0 < size <= MAX_TOKENIZER_BYTES:
        raise ValueError("TOKENIZER_SIZE_OUT_OF_RANGE")
    actual = sha256_file(path)
    if actual != expected_hash:
        raise ValueError("TOKENIZER_HASH_DRIFT")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    model = cfg.get("model", {})
    if any(model.get(key) != value for key, value in REQUIRED_ARCH.items()):
        raise ValueError("UNSUPPORTED_TOKENIZER_MODEL")
    pretok = cfg.get("pre_tokenizer", {})
    normalizer = cfg.get("normalizer", {})
    vocab = model.get("vocab", {})
    if (pretok.get("type"), pretok.get("replacement"), pretok.get("split")) != ("Metaspace", "▁", True):
        raise ValueError("UNSUPPORTED_PRETOKENIZER")
    if (normalizer.get("type"), normalizer.get("content")) != ("Replace", "▁"):
        raise ValueError("UNSUPPORTED_NORMALIZER")
    if tuple(vocab.get(token) for token in ("<pad>", "<eos>", "<bos>")) != (0, 1, 2):
        raise ValueError("SPECIAL_TOKEN_DRIFT")
    return {"sha256": actual, "bytes": size, "vocab_size": len(vocab), "model": model["type"]}


def validate_train_rows(corpus: Path, expected_count: int = 432) -> dict:
    if not corpus.is_file():
        raise ValueError("TRAIN_CORPUS_NOT_FOUND")
    ids: set[str] = set()
    count = 0
    with corpus.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                raise ValueError(f"NON_TRAIN_ROW:{line_number}")
            rid = row.get("id")
            if not isinstance(rid, str) or not rid or rid in ids:
                raise ValueError(f"INVALID_OR_DUPLICATE_ROW_ID:{line_number}")
            tokens = row.get("token_ids")
            if not isinstance(tokens, list) or not tokens or not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in tokens):
                raise ValueError(f"INVALID_TOKEN_IDS:{line_number}")
            ids.add(rid)
            count += 1
    if count != expected_count:
        raise ValueError(f"TRAIN_COUNT_MISMATCH:{count}")
    return {"rows": count, "split": "train", "sha256": sha256_file(corpus)}


def git_value(*args: str) -> str:
    run = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=True)
    return run.stdout.strip()


def preflight(tokenizer: Path, corpus: Path) -> dict:
    return {
        "schema": "rudy.rml10.preflight.v1",
        "release_decision": "NO_GO",
        "native_end_to_end_implemented": False,
        "head": git_value("rev-parse", "HEAD"),
        "dirty_tracked_paths": git_value("diff", "--name-only").splitlines(),
        "tokenizer": validate_tokenizer(tokenizer),
        "train_only": validate_train_rows(corpus),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    p.add_argument("--corpus", type=Path, default=ROOT / "build/rudy_mmbert_lora/rml05_q15_train_tokens.local.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "build/rml10-mmbert/preflight.json")
    args = p.parse_args()
    try:
        report = preflight(args.tokenizer, args.corpus)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2, ensure_ascii=False)
            out.write("\n")
        print(json.dumps({"status": "PASS", "output": str(args.out), "head": report["head"], "train_rows": report["train_only"]["rows"]}))
        return 0
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        print(f"RML10_PREFLIGHT_FAIL:{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
