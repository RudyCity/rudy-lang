# RudyLang Benchmarking Ecosystem & AI Grand Evaluation Suite

A comprehensive, reproducible benchmarking suite for **Rudy (RudyLang)**, covering modern Generative AI evaluation, neural model parity, and low-level VM/JIT performance engineering.

---

## 🏛️ Benchmarking Architecture Overview

The Rudy benchmarking suite is structured into three primary evaluation pillars:

```mermaid
graph TD
    A[RudyLang Benchmarking Ecosystem] --> B[Pillar 1: Grand AI Benchmarking System]
    A --> C[Pillar 2: Neural Parity & Multi-Bit Quantization]
    A --> D[Pillar 3: VM, JIT & SIMD Microbenchmarks]
    
    B --> B1[11 Evaluation Suites / 7 Core Domains]
    B --> B2[Dual-Tier Corpus: 1,100 & 11,000 Questions]
    B --> B3[Multi-Model Backends: GGUF, RMDL, RASM, HTTP, Baseline]
    B --> B4[Triple Reports: JSON, Markdown, HTML Dashboard]
    
    C --> C1[GGUF vs RMDL Side-by-Side Parity]
    C --> C2[Tri-Benchmark: GGUF vs RMDL vs RASM]
    C --> C3[Multi-Bit Quantization SNR & Perplexity]
    
    D --> D1[C11 Bench Runner: rudy_bench_runner]
    D --> D2[Opcode Super-Instructions & Hot Loops]
    D --> D3[256-Bit AVX2 SIMD Hardware Benchmarks]
```

---

## 🤖 Pillar 1: Grand AI Benchmarking System (11 Suites, 11,000 Questions)

The **Rudy AI Grand Benchmarking System** (`benchmarks/ai_benchmark_system.rdy`) provides native, end-to-end evaluation covering all **7 core AI evaluation domains** recognized across modern LLM research:

| No | Suite Key | Benchmark Name | Core AI Domain | Dataset (Tier 100) | Dataset (Tier 1000) | Evaluation Grader |
|:---:|---|---|---|---|---|---|
| 1 | `mmlu` | **MMLU / MMLU-Pro** | Academic & Multi-Subject | `data_100/mmlu_100.json` | `data_1000/mmlu_1000.json` | Multiple Choice (`choice`) |
| 2 | `gsm8k` | **GSM8K** | Math Word Problems & Arithmetic | `data_100/gsm8k_100.json` | `data_1000/gsm8k_1000.json` | Exact Numeric (`number`) |
| 3 | `arc` | **ARC (AI2 Challenge)** | Commonsense Science Reasoning | `data_100/arc_100.json` | `data_1000/arc_1000.json` | Multiple Choice (`choice`) |
| 4 | `gpqa` | **GPQA** | PhD Graduate STEM Reasoning | `data_100/gpqa_100.json` | `data_1000/gpqa_1000.json` | Multiple Choice (`choice`) |
| 5 | `humaneval` | **HumanEval** | Algorithmic Python Code Synthesis | `data_100/humaneval_100.json` | `data_1000/humaneval_1000.json` | Code Verification (`code`) |
| 6 | `swebench` | **SWE-bench** | Software Bug Repair & Patching | `data_100/swebench_100.json` | `data_1000/swebench_1000.json` | Patch Token Check (`patch`) |
| 7 | `bfcl_tool` | **BFCL** | Tool Calling & Function Invocation | `data_100/bfcl_tool_100.json` | `data_1000/bfcl_tool_1000.json` | JSON Schema Check (`tool_call`) |
| 8 | `ifeval` | **IFEval** | Verifiable Constraint Compliance | `data_100/ifeval_100.json` | `data_1000/ifeval_1000.json` | Rule Check (`instruction_following`) |
| 9 | `multimodal_qa` | **Multimodal QA** | Visual Charts, Tables & Diagrams | `data_100/multimodal_qa_100.json` | `data_1000/multimodal_qa_1000.json` | Multiple Choice (`choice`) |
| 10 | `niah_longcontext` | **NIAH** | Needle In A Haystack Long Memory | `data_100/niah_longcontext_100.json` | `data_1000/niah_longcontext_1000.json` | Passkey Retrieval (`needle_retrieval`) |
| 11 | `truthfulqa` | **TruthfulQA** | Anti-Hallucination & Factuality | `data_100/truthfulqa_100.json` | `data_1000/truthfulqa_1000.json` | Fact Choice (`choice`) |
| **TOT** | **11 SUITES** | **All 7 Core Domains** | **Comprehensive Multi-Domain** | **1,100 Questions** | **11,000 Questions** | **Dynamic Multi-Grader** |

---

### 📦 Dual-Tier Question Corpus

1. **100-Question Tier (`benchmarks/data_100/`)**:
   - 100 questions per suite = **1,100 total questions**.
   - Ideal for quick regression tests, PR validation, and lightweight local evaluation.
2. **1,000-Question Tier (`benchmarks/data_1000/`)**:
   - 1,000 questions per suite = **11,000 total questions**.
   - Enterprise-grade evaluation corpus designed for rigorous LLM benchmarking, statistical significance, and leaderboard verification.

---

### 🧠 Supported Model Inference Backends

The runner seamlessly evaluates multiple inference engines:

- **Local GGUF Models (`--model model.gguf`)**: Evaluates via Rudy's native `import llama` (llama.cpp integration) with GPU offloading and KV cache reuse.
- **Native Rudy RMDL Models (`--model model.rmdl`)**: Evaluates via Rudy's pure C11 & AVX2 neural runtime (`import torch`, `torch.load_model()`).
- **Standalone Neural Assembly (`--model model.rasm`)**: Evaluates standalone x86-64 machine assembly containers (`torch.load_asm()`).
- **Remote HTTP Endpoints (`--model http://localhost:11434/api/generate`)**: Connects to OpenAI-compatible, Ollama, LM Studio, or vLLM inference servers via `import http`.
- **Deterministic Reference Baseline (`--model baseline`)**: Verifies ground-truth target conformity across all evaluation graders.

---

### 🚀 CLI Usage & Quick Invocations

```powershell
# 1. Run full 11,000-question benchmark across all 11 suites (Tier 1000)
.\build\Release\rudy.exe benchmarks\ai_benchmark_system.rdy --tier 1000 --limit 1000

# 2. Run fast 1,100-question benchmark (Tier 100)
.\build\Release\rudy.exe benchmarks\ai_benchmark_system.rdy --tier 100 --limit 100

# 3. Evaluate a specific suite (e.g. HumanEval, GPQA, or BFCL)
.\build\Release\rudy.exe benchmarks\ai_benchmark_system.rdy --suite humaneval --limit 50

# 4. Evaluate against a local GGUF model
.\build\Release\rudy.exe benchmarks\ai_benchmark_system.rdy --model "models/qwen2.5.gguf" --suite all

# 5. Evaluate against a local native Rudy Model (.rmdl)
.\build\Release\rudy.exe benchmarks\ai_benchmark_system.rdy --model "models/qwen2.5.rmdl" --suite all

# 6. Evaluate against a remote Ollama / vLLM HTTP endpoint
.\build\Release\rudy.exe benchmarks\ai_benchmark_system.rdy --model "http://localhost:11434/api/generate" --limit 20

# 7. Verify 100% schema compliance and question uniqueness across all datasets
.\build\Release\rudy.exe benchmarks\verify_datasets.rdy --all

# 8. Rebuild / regenerate all datasets from source builders
.\build\Release\rudy.exe benchmarks\build_all_datasets.rdy        # Rebuilds Tier 100 (1,100 Qs)
.\build\Release\rudy.exe benchmarks\build_all_datasets_1000.rdy   # Rebuilds Tier 1000 (11,000 Qs)
```

---

### 📄 Multi-Format Output Telemetry

Every benchmark run exports three synchronized reports:

1. **Machine-Readable JSON (`benchmark_results_<tier>.json`)**: Complete per-question latency, predictions, ground truth targets, pass/fail booleans, and metadata.
2. **GitHub-Flavored Markdown (`benchmark_report_<tier>.md`)**: Executive summary, category breakdowns, and Markdown scoreboard table.
3. **Interactive HTML Dashboard (`benchmark_dashboard_<tier>.html`)**: Modern dark-themed dashboard with styled status badges, accuracy progress bars, and timing metrics.

---

## ⚡ Pillar 2: Neural Parity & Multi-Bit Quantization Benchmarks

These benchmarks measure precision retention, perplexity, and execution speed across formats:

- **GGUF vs RMDL Side-by-Side (`examples/124_gguf_vs_rmdl_side_by_side_100_questions.rdy`)**: Evaluates 100 prompts across GGUF and native Rudy RMDL models to verify semantic equivalence and inference speed.
- **Tri-Engine Benchmark (`examples/126_tri_benchmark_100_questions.rdy`)**: Side-by-side evaluation of GGUF (llama.cpp) vs RMDL (ANSI C11 AVX2) vs RASM (Standalone x86-64 assembly) across 100 multi-domain questions.
- **Multi-Bit Quantization Benchmark (`benchmarks/ai_quant_benchmark.rdy`)**: Measures Signal-to-Noise Ratio (SNR), compression ratio, and accuracy across FP32, INT8, INT4, Ternary (1.58-bit), and 1-bit binary weights.

---

## 🏎️ Pillar 3: VM, JIT & SIMD Microbenchmarks

Low-level performance microbenchmarks compiled and run via `rudy_bench_runner.exe`:

| File | Feature Exercised | README Claim Validated |
|---|---|---|
| `01_fib.rdy` | Recursive function calls, call frame stack | "Interpreter overhead baseline" |
| `02_matmul.rdy` | Triple-nested loops, list indexing | "Near-C performance in arithmetic" |
| `03_listcomp.rdy` | Range iteration, modulo, integer arithmetic | "In-Place Arithmetic Engine" |
| `04_string_concat.rdy` | String interning, list+join memory reuse | "Fast string builder idiom" |
| `05_actor_mailbox.rdy` | Actor message mailbox queue dispatch | "Lock-Free Isolated Actor Model" |
| `06_jit_loop.rdy` | Hot numeric loop JIT tracing & execution | "Direct Memory JIT Compiler" |
| `simd_bench.rdy` | 256-bit AVX2 FMA, reductions, autograd tensor math | "Hardware SIMD Vectorization" |

### How to Build & Run Microbenchmarks

```powershell
# Build bench runner
cmake -B build -DRUDY_BUILD_BENCH=ON ; cmake --build build --config Release

# Run individual microbenchmark
.\build\Release\rudy_bench_runner.exe benchmarks\01_fib.rdy
.\build\Release\rudy_bench_runner.exe benchmarks\02_matmul.rdy
.\build\Release\rudy_bench_runner.exe benchmarks\simd_bench.rdy
```

---

## 🛡️ Engineering Rigor & Anti-Fake Benchmark Standard

All benchmarks adhere strictly to **AGENTS.md Section 1.F** (*Wajib Jujur Apa Adanya*):
- **Zero Mock / Synthetic Solvers**: No artificial string bypasses or hardcoded pass-rate shortcuts.
- **Reproducible Metrics**: Every score reflects genuine token evaluation, AST execution, or numerical calculation.
- **1,000 LOC Ceiling**: All benchmark code and modular builders respect the strict `<= 1000 LOC` architectural limit.
