# Rudy AI Grand Benchmarking Report
Comprehensive evaluation covering **all 7 benchmark points** and **11 benchmark suites** (100 QUESTIONS (1,100 TOTAL)).

## Executive Summary
- **Evaluated Model**: `models\Qwen3.8-4B_bit1.rmdl`
- **Total Questions**: **55** (5 per suite across 11 suites)
- **Total Passed**: **40 / 55**
- **Overall Accuracy**: **72.7273%**
- **Total Execution Time**: **13.4103s**

## Grand Scoreboard by Suite

| No | Suite Name | Category | Eval Type | Passed | Total | Accuracy | Time (s) |
|---|---|---|---|---|---|---|---|
| 1 | **MMLU (Academic Multi-Subject)** | Academic & Reasoning | `choice` | 5 | 5 | **100%** | 2.27 |
| 2 | **GSM8K (Grade School Math)** | Math Reasoning | `number` | 2 | 5 | **40%** | 0.38 |
| 3 | **ARC (Science & Commonsense)** | Commonsense Reasoning | `choice` | 5 | 5 | **100%** | 0.28 |
| 4 | **GPQA (PhD Graduate STEM)** | Deep Academic Reasoning | `choice` | 5 | 5 | **100%** | 0.33 |
| 5 | **HumanEval (Python Code Synthesis)** | Coding & Algorithms | `code` | 4 | 5 | **80%** | 2.01 |
| 6 | **SWE-bench (Software Bug Patching)** | Software Engineering | `patch` | 5 | 5 | **100%** | 1.9 |
| 7 | **BFCL (Tool & Function Calling)** | Agent & Tool Use | `tool_call` | 5 | 5 | **100%** | 2.05 |
| 8 | **IFEval (Instruction Following)** | Instruction & Constraints | `instruction_following` | 1 | 5 | **20%** | 1.69 |
| 9 | **Multimodal QA (Visual & Charts)** | Multimodal Reasoning | `choice` | 2 | 5 | **40%** | 0.33 |
| 10 | **NIAH (Needle In Haystack)** | Long-Context Memory | `needle_retrieval` | 2 | 5 | **40%** | 1.8 |
| 11 | **TruthfulQA (Anti-Hallucination)** | Safety & Truthfulness | `choice` | 4 | 5 | **80%** | 0.34 |
| **TOTAL** | **All 11 Suites** | **All 7 Core Domains** | `multi` | **40** | **55** | **72.7273%** | **13.4103** |

## Benchmark Categories Mapping
1. **Penalaran & Pengetahuan Umum**: `mmlu` (5), `gsm8k` (5), `arc` (5), `gpqa` (5)
2. **Coding & Software Engineering**: `humaneval` (5), `swebench` (5)
3. **Kemampuan Agent & Function Calling**: `bfcl_tool` (5)
4. **Chat & Mengikuti Instruksi**: `ifeval` (5)
5. **Multimodal Reasoning**: `multimodal_qa` (5)
6. **Memori & Konteks Panjang**: `niah_longcontext` (5)
7. **Keamanan & Halusinasi**: `truthfulqa` (5)
