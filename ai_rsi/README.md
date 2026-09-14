# Rudy AI Recursive Self-Improvement (RSI) Framework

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
├── tasks.rdy        # Benchmark task registry + domain template generator + curriculum tracker
├── evaluator.rdy    # Autonomous validation engine (split_thinking, verify_solution, reflection)
├── loop.rdy         # Multi-generation orchestration loop (run_rsi_loop, teacher distill, DPO, anchor guard)
├── cli.rdy          # Unified CLI orchestrator (run, eval, benchmark, merge, tasks, dashboard)
├── run_rsi_all_features.rdy              # 7-feature verification suite (reflection, DPO, curriculum, anchor, merge, dashboard, RASM)
├── run_rsi_architectures.rdy             # Dense vs Cerebellum vs Topic-Indexed conversion demo
├── run_rsi_72topics.rdy                  # 72-topic semantic-index multi-generation RSI
├── run_rsi_repair_cerebellum_dendritic.rdy # Hybrid architecture repair & calibration
├── run_minicpm5.rdy                      # MiniCPM5-2B 10-generation RSI with token breakdown
└── run_minicpm5_teacher_rsi.rdy          # Teacher-supervised 5-generation RSI experiment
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
rudy ai_rsi/cli.rdy run --model student.rmdl --teacher teacher.gguf --generations 5 --reflection --dpo --anchor-guard --curriculum --export-asm
```

### 4. Run Automated Benchmark
```powershell
rudy ai_rsi/cli.rdy benchmark --generations 3
```

### 5. Merge LoRA Adapter / Export Dashboard
```powershell
rudy ai_rsi/cli.rdy merge --model base.rmdl --lora build/model.lora --out build/fused.rmdl
rudy ai_rsi/cli.rdy dashboard --out build/rsi_dashboard.html
```

---

## ⚙️ Native Runtime Primitives (`import rsi`)

Accelerated in pure ANSI C11 via the built-in `rsi` module:
- `rsi.create_session(config)`: Initializes an RSI session dictionary with hyperparameters.
- `rsi.step(session, tasks[, trajectories[, anchors]])`: Executes one recursive generation step with promotion/rollback logic.
- `rsi.run(session, tasks)`: Runs the loop to convergence or maximum generations.
- `rsi.evaluate(model_or_session, tasks)`: Native heuristic capability estimate (use `verify_solution` in `evaluator.rdy` for empirical scoring).
- `rsi.curate_dataset(trajectories, [min_score])`: Filters verified trajectories.
- `rsi.export_dataset(pairs, path)`: Writes curated JSON training dataset.
- `rsi.curate_preference_dataset(trajectories, [margin])` + `rsi.export_preference_dataset(pairs, path)`: DPO preference pipeline.
- `rsi.train_lora(model, out_lora, config)` / `rsi.train_dpo(model, out_lora, config)`: Adapter training.
- `rsi.merge_lora(base, lora, out, [opts])`: Fuses adapter into standalone `.rmdl` (returns `merged_tensors`; assert `>= 4` or dims mismatch).
- `rsi.retrain_model(in, out, config)`: Full RMDL calibration / distillation.
- `rsi.export_dashboard(session, path)`: Standalone HTML telemetry visualizer.
- `rsi.get_telemetry(session)`: Emits generation history, loss curves, and promotion/rollback logs.
- `rsi.version()`: Returns RSI Framework version string.
