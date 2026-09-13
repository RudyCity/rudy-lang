# Rudy AI Recursive Self-Improvement (RSI) Framework (v7.218.0)

Dedicated Deep Learning & Closed-Loop Agentic Self-Improvement Framework for RudyLang.

---

## 🎯 Overview

The **Rudy AI Recursive Self-Improvement (RSI) Framework** establishes a closed-loop agentic learning pipeline where neural models autonomously evaluate their outputs, curate high-quality reasoning trajectories, perform in-place weight calibration, and iteratively improve task capabilities across generations ($G_0 \to G_1 \to \dots \to G_n$) with automated rollback guardrails.

### 5-Stage Closed-Loop Cycle:
1. **Generation & Exploration**: Candidate solutions generated across problem domains with sampling temperature.
2. **Autonomous Verification & Critique**: Evaluates outputs against test suites, execution sandboxes, and assertion contracts.
3. **Self-Distillation & Curation**: Filters verified high-confidence trajectories into next-generation training datasets ($D_{\text{curated}}$).
4. **In-Place Weight Calibration**: Neural weight adaptation via Rudy's native ANSI C autograd engine.
5. **Safety Guardrail & Promotion**: Compares candidate capability against baseline parent; automatically rolls back if regression exceeds threshold.

---

## 📂 Framework Directory Structure

```
ai_rsi/
├── README.md        # Architecture, installation, and operational guide
├── tasks.rdy        # Benchmark task registry across coding, math, reasoning, and agents
├── evaluator.rdy    # Autonomous validation engine with assertion scoring
├── loop.rdy         # Multi-generation orchestration loop & telemetry logging
└── cli.rdy          # Unified CLI orchestrator (run, eval, benchmark, tasks)
```

---

## 🚀 Quick Start & CLI Usage

### 1. Inspect or Generate Benchmark Tasks
```powershell
rudy ai_rsi/cli.rdy tasks --domain coding --count 6
```

### 2. Evaluate Base Model Capabilities
```powershell
rudy ai_rsi/cli.rdy eval --model base_model.rmdl
```

### 3. Run Recursive Self-Improvement Loop
Execute multi-generation recursive training with telemetry:
```powershell
rudy ai_rsi/cli.rdy run --model base_model.rmdl --generations 5 --lr 0.001 --out improved_model.rmdl
```

### 4. Run Automated Benchmark
```powershell
rudy ai_rsi/cli.rdy benchmark --generations 3
```

---

## ⚙️ Native Runtime Primitives (`import rsi`)

Accelerated in pure ANSI C11 via the built-in `rsi` module:
- `rsi.create_session(config)`: Initializes an RSI session dictionary with hyperparameters.
- `rsi.step(session, tasks)`: Executes one recursive generation step with promotion/rollback logic.
- `rsi.run(session, tasks)`: Runs the loop to convergence or maximum generations.
- `rsi.evaluate(model_or_session, tasks)`: Measures pass rates, accuracy, and latency.
- `rsi.curate_dataset(trajectories, [min_score])`: Filters verified trajectories.
- `rsi.get_telemetry(session)`: Emits generation history, loss curves, and promotion/rollback logs.
- `rsi.version()`: Returns RSI Framework version string.
