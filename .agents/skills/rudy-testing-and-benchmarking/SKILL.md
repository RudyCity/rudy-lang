---
name: rudy-testing-and-benchmarking
description: >
  Panduan pengujian (QA), unit testing, pengujian regresi, dan performance benchmarking
  untuk bahasa Rudy (RudyLang v7.7.0+).
  Mencakup penulisan unit test dalam bahasa Rudy (.rdy), eksekusi C Unit Test Runner
  (tests/test_runner.c - 38 test suites), penulisan dan eksekusi benchmark suite
  (benchmarks/bench_runner.c, 01_fib.rdy, 02_matmul.rdy, 03_listcomp.rdy, 04_string_concat.rdy,
  05_actor_mailbox.rdy, 06_jit_loop.rdy), verifikasi kebocoran memori (ASan / Valgrind),
  serta integrasi continuous integration (CI).
  Trigger ketika user menyebut: "rudy test", "test rudy", "rudy testing", "rudy benchmark",
  "bench rudy", "rudy bench runner", "rudy test runner", "uji coba rudy", "benchmark rudy",
  "test_runner.c", "bench_runner.c", "pengujian rudy", "rudy qa", "rudy regression".
metadata:
  author: RudyCity
  version: "7.7.0"
  category: Testing, Benchmarking & QA
---

# Rudy Testing & Benchmarking Guide (`rudy-testing-and-benchmarking`)

Panduan komprehensif untuk pengujian kualitas perangkat lunak (QA), unit testing, validasi regresi, dan benchmarking performa pada ekosistem **Rudy (RudyLang)**.

---

## 1. Menulis Unit Test dengan Modul Bawaan `unittest` (`.rdy`) (v7.104.0)

Rudy menyediakan framework unit testing standar bawaan `import unittest` yang kompatibel dengan Python `unittest.TestCase`:

```rudy
# tests/test_calculator.rdy
import unittest

class CalculatorTest(unittest.TestCase):
    def setUp(self):
        self.base = 10

    def tearDown(self):
        pass

    def test_arithmetic(self):
        self.assertEqual(self.base + 2, 12)
        self.assertEqual(10 * 5, 50)
        self.assertEqual(2 ** 3, 8)
        self.assertTrue(self.base > 0)
        self.assertFalse(self.base < 0)

    def test_collections(self):
        items = ["apple", "banana", "durian"]
        self.assertIn("banana", items)
        self.assertNotIn("orange", items)

    @unittest.skip("menunggu implementasi fitur lanjutan")
    def test_advanced_feature(self):
        pass

if __name__ == "__main__":
    unittest.main()
```

### Menjalankan Unit Test via CLI (`rudy test`):
```powershell
# Menjalankan satu file test
rudy test tests/test_calculator.rdy

# Auto-discovery semua file test (*_test.rdy, test_*.rdy) dalam direktori
rudy test tests/

# Mode verbose dengan nama method dan durasi
rudy test tests/ -v

# Filter berdasarkan pola nama
rudy test tests/ -f "calc"

# Mode fail-fast (berhenti pada kegagalan pertama)
rudy test tests/ --fail-fast

# Ekspor hasil test format JSON
rudy test tests/ --json
```

---

## 2. Menjalankan C Unit Test Suite (`tests/test_runner.c`)

Rudy memiliki test suite komprehensif berbasis C yang mencakup **214 test suites** (Suite #1 s/d #214):

```powershell
# 1. Build project dalam konfigurasi Release
cmake -B build ; cmake --build build --config Release

# 2. Jalankan test runner executable
.\build\Release\rudy_test.exe
```

### Daftar Test Suite Utama yang Dicakup (214 total):
1. Lexer & Token Indentation Stack
2. Compiler & Bytecode Generation
3. Tagged Union `Value` Operations
4. Heap `ObjString`, `ObjList`, `ObjDict`
5. Closures & Upvalues Capture
6. Classes, Instances & OOP Single Inheritance
7. List Comprehensions
8. Pattern Matching (`match`/`case`)
9. Generational GC Nursery & Tenured Sweeps
10. `asyncio` Coroutine Scheduler & Gather
11. `actor` Isolated Mailbox Message Passing
12. `threading` OS Locks, RLock, Condition & Event
13. `socket` TCP/UDP & `http.get` Networking
14. `tensor` Engine & Matmul `@`
15. `gpu` Device Probe & Offload
16. `jit` Loop Native Emission
17. Auto-formatter Comment Preservation
18. Version Synchronization Guard (`rudy_version_check`)
... *(Suite #19 s/d #199 — fitur lanjutan: JSX/React, WebSocket, GGUF, RMDL, Neural Assembly, Topic Indexing, Mmap)*
200. Neural Assembly Suite (`testNeuralAssemblySuite`)
201. Knowledge Distillation & Calibration Retrain Suite (`testDistillRetrainSuite`)
202. BPE Rank-Priority Merges & Tokenizer Parity Suite (`testAiBpeMergesSuite`)
203. Native CUDA GPU Autograd & Neural Engine Suite (`testCudaNeuralAutogradSuite`)
204. DeepSeek V4.1-Flash Native Architectures Suite (`testDeepSeekNativeArchSuite`)
205. Language Core Features Suite (`testLanguageCoreFeaturesSuite`)
206. Language Protocols and Itertools Suite (`testLanguageProtocolsAndItertoolsSuite`)
207. Default Runtime Init Script Suite (`testCliInitRuntimeSuite`)
208. Real Python Library Syntax & Polyglot Parity Suite (`testRealPythonLibrarySyntaxSuite`)
209. Semantic Topic Indexing & Category-Aware Sparse FFN Suite (`testAiTopicIndexSuite`)
210. NVMe SSD Zero-Copy Mmap & Active Neuron LRU Cache Suite (`testAiRmdlMmapSuite`)
211. 3-Tier Neural Engine (NVIDIA CUDA GPU Offload & AVX2 GEMV Tuning) Suite (`testAiCudaGpuOffloadSuite`)
212. AI Recursive Self-Improvement (RSI) Framework Suite (`testAiRsiFrameworkSuite`)
213. Biologically Inspired Dendritic Micro-Neuron Architecture Suite (`testDendriticArchSuite`)
214. **Comprehensive Dendritic Micro-Neuron Ecosystem Suite (`testDendriticEcosystemSuite`)**
215. **GGUF Dendritic Micro-Neuron Conversion & Tri-Biological Architecture Suite (`testGgufDendriticSuite`)**
216. **5-Pillar Model Compression Engine Suite (`testModelCompressionSuite`)**

---

## 3. Eksekusi Skrip Contoh Verifikasi (`examples/*.rdy`)

Selalu pastikan seluruh skrip contoh resmi dapat dieksekusi tanpa error:

```powershell
.\build\Release\rudy.exe examples\01_hello.rdy
.\build\Release\rudy.exe examples\02_control_flow.rdy
.\build\Release\rudy.exe examples\03_functions.rdy
.\build\Release\rudy.exe examples\04_data_structures.rdy
.\build\Release\rudy.exe examples\05_file_io.rdy
.\build\Release\rudy.exe examples\06_algorithms.rdy
.\build\Release\rudy.exe examples\11_tensor_gpu.rdy
.\build\Release\rudy.exe examples\27_asyncio_coroutines.rdy
.\build\Release\rudy.exe examples\28_actor_model_concurrency.rdy
.\build\Release\rudy.exe examples\143_dendritic_micro_neurons.rdy
.\build\Release\rudy.exe examples\144_dendritic_deep_ecosystem.rdy
.\build\Release\rudy.exe examples\145_gguf_dendritic_tri_biological.rdy
```

---

## 4. Benchmark Suites (`benchmarks/`)

Rudy menyediakan benchmark harness untuk mengukur metrik kecepatan eksekusi, throughput, dan pemakaian memori:

```powershell
# Jalankan C Benchmark Runner
.\build\Release\rudy_bench.exe
```

### Benchmark Skrip Rudy:
| Benchmark | File | Target Pengukuran |
|---|---|---|
| Fibonacci | `benchmarks/01_fib.rdy` | Kecepatan pemanggilan fungsi rekursif dan alokasi stack frame |
| Matmul | `benchmarks/02_matmul.rdy` | Performa matrix multiplication (Interpreted vs Tensor vs GPU) |
| List Comp | `benchmarks/03_listcomp.rdy` | Kecepatan alokasi dynamic array dan loop filtering |
| String Concat | `benchmarks/04_string_concat.rdy` | Overhead alokasi heap dan string interning |
| Actor Mailbox | `benchmarks/05_actor_mailbox.rdy` | Throughput pesan inter-thread lock-free message passing |
| JIT Loop | `benchmarks/06_jit_loop.rdy` | Speedup eksekusi JIT native machine code vs VM bytecode |

---

## 5. Audit Memori & Deteksi Leak (ASan / Valgrind)

Untuk memastikan tidak ada memory leak, buffer overflow, atau use-after-free:

### Menggunakan AddressSanitizer (MSVC / GCC / Clang):
```powershell
cmake -B build_asan -DCMAKE_C_FLAGS="-fsanitize=address" ; cmake --build build_asan ; .\build_asan\rudy_test.exe
```

### Menggunakan Valgrind (Linux / WSL):
```bash
valgrind --leak-check=full --show-leak-kinds=all ./build/rudy_test
```
