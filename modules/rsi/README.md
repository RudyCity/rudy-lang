# Rudy AI Recursive Self-Improvement (RSI) Framework

The **Rudy AI RSI Framework** is an autonomous, closed-loop recursive self-improvement engine designed for local and edge LLMs/SLMs (such as MiniCPM, LLaMA, Qwen, DeepSeek, and custom RMDL models). It seamlessly combines ultra-low latency C runtime primitives with high-level agentic learning workflows in Rudy.

---

## 🏛️ Architecture Overview

```mermaid
flowchart TD
    A[Base Model .rmdl / .gguf] --> B[Task Generator & Curriculum]
    B --> C[Candidate Model Inference]
    C --> D[Tokenizer & <think> Parser]
    D --> E[Fuzzy Verifier & Self-Reflection]
    E -->|Success Target Hit| F[Curate High-Margin Dataset]
    E -->|Failure / Rejection| G[Negative Pairs Curation]
    F & G --> H[DPO / LoRA / QAT Weight Calibration]
    H --> I{Regression / Forgetting Guard}
    I -->|Score >= Best & Anchor Pass| J[Promote Checkpoint]
    I -->|Regression Detected| K[Rollback & Fallback]
    J --> L[Telemetry & Interactive Dashboard]
    K --> L
    L -->|Iterative Generation Loop| B
```

---

## 📦 Package Modules

| Module | File | Purpose |
|---|---|---|
| `rsi` | `__init__.rdy` | Package entrypoint unifying native C primitives and high-level extensions. |
| `rsi.evaluator` | `evaluator.rdy` | Boundary parser `<think>`, token estimator, fuzzy solution verifier, self-reflection. |
| `rsi.tasks` | `tasks.rdy` | Dynamic multi-domain task generation (`store`, `coding`, `math`, `reasoning`), anchor tasks, curriculum tracker. |
| `rsi.loop` | `loop.rdy` | Closed-loop recursive training runner, DPO, teacher distillation, guardrail rollbacks. |
| `rsi.minicpm` | `minicpm.rdy` | Hardware-accelerated (CUDA GPU) retraining pipeline specifically tuned for MiniCPM5. |
| `rsi.cli` | `cli.rdy` | CLI command router & argument dispatcher for `rudy rsi`. |

---

## 🚀 CLI Usage (`rudy rsi`)

Available globally from any terminal directory:

```bash
# Display help and options
rudy rsi --help

# Show RSI engine version
rudy rsi version

# Inspect or generate dynamic benchmark tasks
rudy rsi tasks --domain store --count 5

# Run benchmark evaluation
rudy rsi eval --model models/base.rmdl

# Run autonomous multi-generation improvement loop
rudy rsi run --model models/base.rmdl --generations 5 --lr 0.001 --dashboard

# Retrain MiniCPM5 on GPU
rudy rsi retrain-minicpm --model models/MiniCPM5-2B-Q4_K_M.gguf --gpu-layers 42 --generations 3

# Fuse trained LoRA adapter into base weights
rudy rsi merge --model base.rmdl --lora adapter.lora --out fused.rmdl

# Export interactive telemetry dashboard from session JSON
rudy rsi dashboard --session history.json --out build/dashboard.html
```

---

## 🐍 Code Usage (Cross-Project Import)

```python
import rsi
from rsi import (
    split_thinking,
    verify_solution,
    generate_custom_tasks,
    CurriculumTracker,
    run_rsi_loop
)

# 1. Native C Engine Primitives
session = rsi.create_session({
    "model_path": "models/base.rmdl",
    "max_generations": 5,
    "lr": 0.001,
    "convergence_threshold": 0.95
})

# 2. Extract Reasoning Tokens vs Response Text
output = "<think>\nAnalyzing query parameters...\n</think>\nResult: 42"
parsed = split_thinking(output)
print(f"Reasoning : {parsed['thinking']}")
print(f"Answer    : {parsed['response']}")
print(f"Tokens    : {parsed['total_tokens']}")

# 3. Dynamic Task Generation & Curriculum
tasks = generate_custom_tasks("store", count=4)
curriculum = CurriculumTracker(initial_level=1, advance_threshold=0.8)
curriculum.update(tier=1, score=0.92)

# 4. Step or Complete Run
result = rsi.step(session, tasks)
print(f"Generation Result: {result['action']} (Score: {result['score']:.2f})")

# 5. Export Dashboard
rsi.export_dashboard(session, "build/rsi_dashboard.html")
```

---

## 🛡️ Safety & Guardrails
- **Anti-Catastrophic Forgetting**: Pre-calibrated anchor benchmark tasks guarantee base model general skills are preserved.
- **Auto-Rollback**: Any candidate weight update with regression exceeding tolerance threshold is automatically rolled back.
- **Cross-Platform Parent Dir Assurance**: Checkpoint models, datasets, and dashboards automatically create parent directories.
