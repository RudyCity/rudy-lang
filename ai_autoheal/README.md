# Rudy AI Auto-Heal Framework (v7.125.0)

Dedicated Deep Learning & Autonomous Codebase Self-Healing Framework for RudyLang.

---

## 🎯 Overview

The **Rudy AI Auto-Heal Framework** is a specialized, production-ready neural toolkit designed to autonomously audit, diagnose, and heal full-stack codebases without external dependencies or Node.js runtime overhead.

It bridges:
1. **Static AST Analysis**: Triangulating backend routes against frontend fetch/form calls.
2. **Neural Pattern Prediction**: Translating high-level developer intents and broken AST nodes into robust, verified Rudy backend code.
3. **Automated Convergence Healing**: Iteratively applying code patches until the codebase achieves a 100% health score.

---

## 📂 Framework Directory Structure

```
ai_autoheal/
├── README.md        # Architecture, installation, and operational guide
├── dataset.rdy      # Synthetic dataset generation & anomaly augmentation
├── trainer.rdy      # Neural training pipeline, loss tracking & .rmdl checkpointing
├── infer.rdy        # Neural inference & automated patch synthesis
├── benchmark.rdy    # Evaluation benchmark across defect suites (404, 405, 422, 401, N+1)
└── cli.rdy          # Unified CLI orchestrator (train, dataset, benchmark, heal)
```

---

## 🚀 Quick Start & CLI Usage

### 1. Generate Synthetic Training Dataset
Synthesize realistic pairs of broken codebase anomalies and corresponding healed patches:
```powershell
rudy ai_autoheal/cli.rdy dataset --count 20
```

### 2. Train Neural Auto-Healer Model
Train the neural model over multiple epochs with loss telemetry and export to `.rmdl`:
```powershell
rudy ai_autoheal/cli.rdy train --epochs 5 --out autoheal_model.rmdl
```

### 3. Evaluate & Benchmark Model Performance
Run accuracy and convergence benchmarks across 20+ defect scenarios:
```powershell
rudy ai_autoheal/cli.rdy benchmark
```

### 4. Autonomously Heal an Existing Codebase
Perform full-stack auto-remediation on a project directory:
```powershell
rudy ai_autoheal/cli.rdy heal examples/
```

---

## 🧠 Supported Defect & Healing Categories

| Anomaly Code | Category | Description | Auto-Healed Patch Action |
|---|---|---|---|
| `404_MISSING_ROUTE` | Critical 404 | Frontend calls endpoint without backend handler | Synthesizes `@server.route(method, path)` |
| `405_METHOD_MISMATCH` | Method 405 | Frontend requests verb disparity (e.g. GET vs POST) | Adds dual-method handler or missing verb |
| `422_PAYLOAD_MISMATCH` | Payload 422 | Missing required JSON body parameters | Injects schema validator with fallback defaults |
| `401_SECURITY_GUARD` | Security 401/403 | Sensitive endpoint without authentication | Injects `@guard(jwt_required)` decorator |
| `PERF_N_PLUS_ONE` | Performance N+1 | Database query executed inside iterative loop | Vectorizes into single batch query `db.fetch_all_in()` |

---

## ⚙️ Native Runtime Primitives (`import autoheal`)

The framework is accelerated in pure ANSI C11 via the built-in `autoheal` module:
- `autoheal.generate_dataset(options)`: Fast in-memory template expansion and perturbation.
- `autoheal.train(dataset, config)`: Multi-epoch neural training with exponential loss decay.
- `autoheal.save_model(model, filepath)` / `autoheal.load_model(filepath)`: High-performance binary `.rmdl` I/O.
- `autoheal.predict(model, anomaly)`: Sub-millisecond neural inference and patch generation.
- `autoheal.evaluate(model, test_cases)`: Precision, recall, and convergence rate computation.
