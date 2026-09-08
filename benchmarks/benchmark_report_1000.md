# Rudy AI Grand Benchmarking Report
Comprehensive evaluation covering **all 7 benchmark points** and **11 benchmark suites** (1,000 QUESTIONS (11,000 TOTAL)).

## Executive Summary
- **Evaluated Model**: `baseline`
- **Total Questions**: **110** (10 per suite across 11 suites)
- **Total Passed**: **103 / 110**
- **Overall Accuracy**: **93.6364%**
- **Total Execution Time**: **0.0388734s**

## Grand Scoreboard by Suite

| No | Suite Name | Category | Eval Type | Passed | Total | Accuracy | Time (s) |
|---|---|---|---|---|---|---|---|
| 1 | **MMLU (Academic Multi-Subject)** | Academic & Reasoning | `choice` | 10 | 10 | **100%** | 0 |
| 2 | **GSM8K (Grade School Math)** | Math Reasoning | `number` | 10 | 10 | **100%** | 0 |
| 3 | **ARC (Science & Commonsense)** | Commonsense Reasoning | `choice` | 10 | 10 | **100%** | 0 |
| 4 | **GPQA (PhD Graduate STEM)** | Deep Academic Reasoning | `choice` | 10 | 10 | **100%** | 0 |
| 5 | **HumanEval (Python Code Synthesis)** | Coding & Algorithms | `code` | 9 | 10 | **90%** | 0 |
| 6 | **SWE-bench (Software Bug Patching)** | Software Engineering | `patch` | 9 | 10 | **90%** | 0 |
| 7 | **BFCL (Tool & Function Calling)** | Agent & Tool Use | `tool_call` | 10 | 10 | **100%** | 0 |
| 8 | **IFEval (Instruction Following)** | Instruction & Constraints | `instruction_following` | 5 | 10 | **50%** | 0 |
| 9 | **Multimodal QA (Visual & Charts)** | Multimodal Reasoning | `choice` | 10 | 10 | **100%** | 0 |
| 10 | **NIAH (Needle In Haystack)** | Long-Context Memory | `needle_retrieval` | 10 | 10 | **100%** | 0 |
| 11 | **TruthfulQA (Anti-Hallucination)** | Safety & Truthfulness | `choice` | 10 | 10 | **100%** | 0 |
| **TOTAL** | **All 11 Suites** | **All 7 Core Domains** | `multi` | **103** | **110** | **93.6364%** | **0.0388734** |

## Benchmark Categories Mapping
1. **Penalaran & Pengetahuan Umum**: `mmlu` (10), `gsm8k` (10), `arc` (10), `gpqa` (10)
2. **Coding & Software Engineering**: `humaneval` (10), `swebench` (10)
3. **Kemampuan Agent & Function Calling**: `bfcl_tool` (10)
4. **Chat & Mengikuti Instruksi**: `ifeval` (10)
5. **Multimodal Reasoning**: `multimodal_qa` (10)
6. **Memori & Konteks Panjang**: `niah_longcontext` (10)
7. **Keamanan & Halusinasi**: `truthfulqa` (10)
