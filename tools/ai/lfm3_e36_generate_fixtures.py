#!/usr/bin/env python3
"""Generate verified deterministic long-context prompt fixtures for E36.
Token counts are certified against the official LiquidAI LFM3 tokenizer.
"""
from pathlib import Path
import hashlib
import json
from tokenizers import Tokenizer

TOKENIZER_JSON = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--LiquidAI--LFM3-1.7B" / "snapshots"
    / "ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7" / "tokenizer.json"
)

TEXT_BLOCK = (
    "Liquid neural networks and hybrid linear recurrent architectures represent a departure from standard Transformer paradigms. "
    "By incorporating continuous-time dynamical systems, state-space representations, and gated causal convolutions alongside multi-head self-attention. "
    "In large foundation models such as LFM3-1.7B, the backbone is organized into multiple blocks that interleave short convolutional operators with group-query attention. "
    "Global attention layers operate across the full context window, requiring quadratic or optimized linear kv-cache management to maintain high throughput. "
    "Sliding-window attention layers constrain attention computation to a local neighborhood of tokens, mitigating memory footprint while preserving fine-grained dependencies. "
    "Quantization schemes such as Q4_K_M, Q6_K, and Q8_0 compress projection weights while preserving numerical fidelity across downstream language evaluations. "
    "During the prefill phase, all prefix tokens are evaluated in causal topological order to populate the key and value cache tables across all attention modules. "
    "Subsequent autoregressive generation proceeds step-by-step using greedy argmax selection or nucleus sampling under tight latency constraints. "
    "Proper memory admission checks and hardware cache locality ensure that process resident set size remains bounded under strict container memory quotas. "
    "The memory hierarchy benefits significantly from time-major layout access patterns during long-sequence reduction across cached key and value states. "
    "Verification of deterministic floating point operations ensures that identical token sequences and identical greedy logits emerge across runs. "
    "Autoregressive generation models execute deep residual streams where RMSNorm scales each hidden vector before linear projection into query, key, and value subspaces. "
)

def make_fixture(target_user_tokens: int, tok: Tokenizer, out_path: Path):
    reps = (target_user_tokens // 200) + 2
    big = TEXT_BLOCK * reps
    tokens = tok.encode(big, add_special_tokens=False).ids
    sub = tokens[:target_user_tokens]
    decoded = tok.decode(sub)
    actual_tokens = len(tok.encode(decoded, add_special_tokens=False).ids)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(decoded, encoding="utf-8")
    return decoded, actual_tokens

def main():
    if not TOKENIZER_JSON.is_file():
        raise SystemExit(f"Missing {TOKENIZER_JSON}")
    tok = Tokenizer.from_file(str(TOKENIZER_JSON))

    # 512-token fixture (user text ~512 tokens, prompt ~537 tokens)
    txt512, n512 = make_fixture(512, tok, Path("tests/fixtures/lfm3_e36_prompt_512.txt"))
    # 2048-token fixture (user text ~2048 tokens, prompt ~2073 tokens)
    txt2048, n2048 = make_fixture(2048, tok, Path("tests/fixtures/lfm3_e36_prompt_2048.txt"))

    manifest = {
        "tokenizer_sha256": hashlib.sha256(TOKENIZER_JSON.read_bytes()).hexdigest(),
        "fixtures": {
            "prompt_512": {
                "file": "tests/fixtures/lfm3_e36_prompt_512.txt",
                "bytes": len(txt512.encode("utf-8")),
                "user_tokens": n512,
                "sha256": hashlib.sha256(txt512.encode("utf-8")).hexdigest(),
            },
            "prompt_2048": {
                "file": "tests/fixtures/lfm3_e36_prompt_2048.txt",
                "bytes": len(txt2048.encode("utf-8")),
                "user_tokens": n2048,
                "sha256": hashlib.sha256(txt2048.encode("utf-8")).hexdigest(),
            }
        }
    }
    Path("tests/fixtures/lfm3_e36_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Generated fixtures successfully:")
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
