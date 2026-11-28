#!/usr/bin/env python3
from pathlib import Path
from tokenizers import Tokenizer

TOKENIZER_JSON = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--LiquidAI--LFM3-1.7B" / "snapshots"
    / "ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7" / "tokenizer.json"
)

tok = Tokenizer.from_file(str(TOKENIZER_JSON))

text_block = (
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

for target in [500, 512, 540, 1024, 2048]:
    reps = (target // 200) + 2
    big = text_block * reps
    tokens = tok.encode(big, add_special_tokens=False).ids
    sub = tokens[:target]
    decoded = tok.decode(sub)
    actual_tokens = len(tok.encode(decoded, add_special_tokens=False).ids)
    system_text = "You are a helpful and precise technical assistant."
    chatml = f"<|startoftext|><|im_start|>system\n{system_text}<|im_end|>\n<|im_start|>user\n{decoded}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    chat_tokens = tok.encode(chatml, add_special_tokens=False).ids
    print(f"Target: {target} -> Decoded string bytes: {len(decoded.encode('utf-8'))}, User tokens: {actual_tokens}, Total ChatML prompt tokens: {len(chat_tokens)}")
