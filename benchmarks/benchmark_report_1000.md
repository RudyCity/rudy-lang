# Rudy AI Grand Benchmarking Report
Comprehensive evaluation covering **all 7 benchmark points** and **11 distinct benchmark suites** with **100 questions per benchmark (1,100 total questions)**.

## Executive Summary
- **Evaluated Model**: `baseline`
- **Total Questions**: **1100** (100 per suite across 11 suites)
- **Total Passed**: **963 / 1100**
- **Overall Accuracy**: **87.5455%**
- **Total Execution Time**: **0.0593705s**

## Grand Scoreboard by Suite

| No | Suite Name | Category | Eval Type | Passed | Total | Accuracy | Time (s) |
|---|---|---|---|---|---|---|---|
| 1 | **MMLU (Academic Multi-Subject)** | Academic & Reasoning | `choice` | 100 | 100 | **100%** | 0 |
| 2 | **GSM8K (Grade School Math)** | Math Reasoning | `number` | 100 | 100 | **100%** | 0 |
| 3 | **ARC (Science & Commonsense)** | Commonsense Reasoning | `choice` | 100 | 100 | **100%** | 0 |
| 4 | **GPQA (PhD Graduate STEM)** | Deep Academic Reasoning | `choice` | 100 | 100 | **100%** | 0 |
| 5 | **HumanEval (Python Code Synthesis)** | Coding & Algorithms | `code` | 48 | 100 | **48%** | 0.01 |
| 6 | **SWE-bench (Software Bug Patching)** | Software Engineering | `patch` | 92 | 100 | **92%** | 0 |
| 7 | **BFCL (Tool & Function Calling)** | Agent & Tool Use | `tool_call` | 100 | 100 | **100%** | 0 |
| 8 | **IFEval (Instruction Following)** | Instruction & Constraints | `instruction_following` | 23 | 100 | **23%** | 0.01 |
| 9 | **Multimodal QA (Visual & Charts)** | Multimodal Reasoning | `choice` | 100 | 100 | **100%** | 0 |
| 10 | **NIAH (Needle In Haystack)** | Long-Context Memory | `needle_retrieval` | 100 | 100 | **100%** | 0 |
| 11 | **TruthfulQA (Anti-Hallucination)** | Safety & Truthfulness | `choice` | 100 | 100 | **100%** | 0 |
| **TOTAL** | **All 11 Suites** | **All 7 Core Domains** | `multi` | **963** | **1100** | **87.5455%** | **0.0593705** |

## Benchmark Categories Mapping
1. **Penalaran & Pengetahuan Umum**: `mmlu` (100), `gsm8k` (100), `arc` (100), `gpqa` (100)
2. **Coding & Software Engineering**: `humaneval` (100), `swebench` (100)
3. **Kemampuan Agent & Function Calling**: `bfcl_tool` (100)
4. **Chat & Mengikuti Instruksi**: `ifeval` (100)
5. **Multimodal Reasoning**: `multimodal_qa` (100)
6. **Memori & Konteks Panjang**: `niah_longcontext` (100)
7. **Keamanan & Halusinasi**: `truthfulqa` (100)
