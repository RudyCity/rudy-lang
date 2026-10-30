# Rudy Native Inference Runtime Master Plan

Date: 2026-10-30  
Workspace: `G:\project\rudy-lang`  
Branch: `master`  
Status: **PLANNED — implementation not started**  

## 1. Objective

Build a first-party inference runtime inside Rudy that can load and execute real GGUF model weights **without a llama.cpp runtime dependency**.

The target end state is:

```text
GGUF / Rudy model file
        |
        v
Rudy model loader
        |
        +--> tokenizer
        +--> tensor registry / mmap
        +--> architecture adapter
        +--> native execution graph
        +--> CPU / GPU kernels
        +--> KV cache
        +--> sampler
        +--> VRAM -> RAM -> NVMe scheduler
        |
        v
Rudy serving / streaming API
```

Runtime independence means:

- no `llama.dll`;
- no `ggml.dll`;
- no llama.cpp C ABI at runtime;
- no model execution delegated to llama.cpp;
- Rudy owns tensor loading, execution, memory scheduling, sampling and serving.

During development, llama.cpp or vendor runtimes may be used **only as an offline oracle/reference** for parity tests. They must never be required by the final Rudy runtime.

---

## 2. Why this is needed

Rudy already has several important foundations:

- GGUF metadata parsing;
- quant/dequant helpers;
- an early `gguf_pure_inference` module;
- AVX2 paths;
- RMDL support;
- tensor mmap/file/CUDA adapters;
- bounded transfer queue;
- VRAM/RAM/disk budget accounting;
- tensor residency metadata;
- layer prefetch planning;
- three-tier cache/scheduler foundation;
- serving infrastructure.

However, the current `gguf_pure_inference.c` is **not a real model executor yet**.

The current generation path still synthesizes parts of the computation, including token embeddings/projections/logits, rather than binding every operation to the actual model tensors.

Therefore, this project must replace the synthetic path with a real, auditable transformer execution engine.

---

## 3. Product strategy

Do **not** try to replace all of llama.cpp in one step.

Model support order:

1. **BitNet b1.58 2B4T**
2. **LFM3 text model (~1.7B / 2B class)**
3. Qwen/Llama-compatible dense transformer family
4. additional hybrid/MoE architectures
5. vision/audio only after text runtime is stable

Reason:

- BitNet is already deeply studied in Rudy;
- official weights and parity evidence already exist;
- I2_S semantics are known;
- tokenizer and generation parity baselines already exist;
- BitNet is ideal for validating a memory-efficient CPU-native runtime.

LFM3 becomes the second architecture to prove that Rudy's engine is genuinely architecture-extensible rather than a BitNet-specific implementation.

---

## 4. Non-goals for the first release

The first release does not need:

- every GGUF quant type;
- every transformer architecture;
- training;
- speculative decoding;
- distributed inference;
- multi-GPU;
- vision;
- audio;
- arbitrary custom operators;
- maximum performance on every CPU.

Correctness, memory safety and deterministic parity come before breadth.

---

# 5. Target architecture

## 5.1 Runtime layers

### Layer A — Model container

Responsibilities:

- open GGUF;
- validate header/version/alignment;
- parse metadata;
- enumerate tensors;
- map tensor offsets;
- expose immutable tensor descriptors;
- support mmap and file-backed access;
- verify bounds and corruption.

Proposed module family:

```text
rudy_model_container.*
rudy_gguf_reader.*
rudy_tensor_registry.*
```

No architecture-specific computation belongs here.

---

## 5.2 Architecture descriptor

Each supported model registers an architecture implementation:

```c
typedef struct RudyModelArchOps {
    bool (*probe)(const RudyModelMetadata*);
    bool (*validate)(const RudyModel*);
    bool (*create_runtime)(RudyModel*, RudyRuntimeContext*);
    bool (*prefill)(RudyRuntimeContext*, ...);
    bool (*decode)(RudyRuntimeContext*, ...);
    void (*destroy)(RudyRuntimeContext*);
} RudyModelArchOps;
```

Initial adapters:

```text
bitnet_b158
lfm3
llama_dense
qwen_dense
```

Architecture adapters define graph/layout semantics, not low-level kernels.

---

## 5.3 Tensor operation layer

Common operators:

- embedding lookup;
- RMSNorm;
- LayerNorm if needed;
- matrix-vector;
- matrix-matrix for prefill;
- Q/K/V projection;
- RoPE;
- grouped-query attention;
- causal attention;
- softmax;
- residual add;
- SwiGLU / ReLU² / architecture-specific activation;
- output projection;
- LM head;
- convolution/state-space operators when required by LFM3.

Each operator has:

```text
reference scalar implementation
        |
        +--> AVX2 implementation
        +--> AVX-512 implementation
        +--> CUDA implementation
```

The scalar implementation is the correctness oracle.

---

## 5.4 Quantized kernels

Priority order:

### Required for BitNet

- I2_S / ternary weight path;
- I8_S activation path where applicable;
- FP32 accumulation;
- vectorized ternary dot product;
- architecture-correct scaling.

### Required for LFM3 GGUF

Implement only quant formats actually present in the selected certification artifact first.

Likely initial set:

- F32
- F16
- BF16
- Q4_0
- Q4_K
- Q5_K if required
- Q6_K if required
- Q8_0

Do not implement unused formats merely for completeness.

---

## 5.5 Tokenizer runtime

Tokenizer must be first-party Rudy runtime code.

Requirements:

- vocabulary loading from GGUF;
- merges;
- BPE;
- SentencePiece-style behavior where required;
- byte fallback;
- UTF-8 correctness;
- special tokens;
- BOS/EOS;
- chat-template-independent raw tokenization;
- detokenization;
- streaming detokenization.

Certification rule:

```text
100% exact token ID parity on certification corpus
```

Tokenization parity is mandatory before model output parity.

---

## 5.6 KV cache

Create a runtime-owned KV cache with:

- per-layer K/V storage;
- configurable context;
- GQA-aware layout;
- F16/BF16 initial format;
- optional quantized KV later;
- page/block allocator;
- session reset;
- prefix reuse later;
- hard memory budget;
- overflow protection.

The cache must integrate with the existing residency and memory budget framework.

---

## 5.7 Sampling

Native sampler stack:

- greedy / argmax;
- temperature;
- top-k;
- top-p;
- min-p;
- repetition penalty;
- frequency/presence penalties if needed;
- deterministic seed;
- EOS handling.

Initial certification is greedy only.

Sampling features are added only after greedy token parity passes.

---

## 5.8 Memory residency

The native engine must use Rudy's three-tier memory architecture directly:

```text
VRAM
  ^
  |
RAM
  ^
  |
mmap / NVMe
```

Important change from the current scheduler work:

The scheduler must own **real tensors used by the decoder**, not a parallel cache detached from model execution.

Required invariants:

- active tensor cannot be evicted;
- in-flight tensor cannot be reused;
- destination reservation happens before source release;
- transfer commit happens only after validation;
- stale generation handles are rejected;
- decoder sees a stable tensor pointer for the duration of an operation.

---

# 6. Implementation phases

## R0 — Baseline and freeze

Goal: establish immutable reference evidence.

Tasks:

- [ ] Record current `master` HEAD.
- [ ] Build Rudy Release.
- [ ] Run full `rudy_test`.
- [ ] Record current 223/223 or latest test count.
- [ ] Record BitNet official artifact SHA-256.
- [ ] Record current BitNet reference outputs.
- [ ] Record LFM3 selected artifact/revision/SHA-256.
- [ ] Capture CPU/RAM/GPU hardware.
- [ ] Capture external oracle benchmarks for both models.
- [ ] Create benchmark prompts and expected token IDs.

Deliverable:

```text
docs/audits/YYYY-MM-DD-rudy-native-runtime-r0-baseline.md
```

Gate:

**No implementation before reproducible baselines exist.**

---

## R1 — Real tensor binding

Goal: eliminate synthetic weight behavior from the native path.

Tasks:

- [ ] Build immutable GGUF tensor registry.
- [ ] Map tensor name -> descriptor -> file offset.
- [ ] Validate dimensions and quant type.
- [ ] Add checked tensor view APIs.
-
 [ ] Add architecture-independent tensor lookup.
- [ ] Bind token embedding to real tensor weights.
- [ ] Bind LM head to real tensor weights.
- [ ] Remove synthetic embedding generation.
- [ ] Remove synthetic logits generation.
- [ ] Fail closed if required tensors are absent.

Current synthetic behavior such as:

```text
hidden[d] = sin(...)
score += hidden[d] * sin(...)
```

must not exist in the certified real-model execution path.

Gate:

- real embedding row equals reference within tolerance;
- real LM-head logits match a reference micro-test;
- malformed tensor offsets are rejected.

---

## R2 — Native tokenizer

Goal: Rudy can tokenize/detokenize both BitNet and LFM3 without external libraries.

Tasks:

- [ ] tokenizer metadata parser;
- [ ] vocabulary table;
- [ ] merges;
- [ ] special token table;
- [ ] byte fallback;
- [ ] UTF-8 streaming decoder;
- [ ] tokenizer architecture/profile selection.

Certification corpus:

- English;
- Indonesian;
- punctuation;
- emoji;
- whitespace;
- mixed Unicode;
- chat markers;
- long strings;
- malformed UTF-8 handling.

Gate:

- BitNet exact token parity: **100%**;
- LFM3 exact token parity: **100%** on the selected corpus.

---

## R3 — Scalar reference math

Goal: build a slow but unquestionably correct execution engine.

Implement scalar C11 versions of:

- [ ] F32 matvec;
- [ ] F16/BF16 conversion;
- [ ] quantized dot path;
- [ ] RMSNorm;
- [ ] RoPE;
- [ ] attention;
- [ ] GQA;
- [ ] softmax;
- [ ] residual;
- [ ] activation;
- [ ] LM head.

For BitNet:

- [ ] I2_S decode;
- [ ] I2_S matvec;
- [ ] activation quant/scaling;
- [ ] ReLU²;
- [ ] tied embedding handling.

Rule:

**Scalar code is never deleted after optimization.**

It remains the numerical oracle for SIMD and CUDA tests.

Gate:

Every optimized operator must be testable against scalar reference output.

---

## R4 — BitNet real forward pass

Goal: one full BitNet layer and then full model forward using real tensors.

Tasks:

- [ ] architecture metadata probe;
- [ ] exact tensor schema validator;
- [ ] embedding;
- [ ] attention norm;
- [ ] Q/K/V;
- [ ] RoPE;
- [ ] GQA attention;
- [ ] output projection;
- [ ] FFN norm;
- [ ] BitNet FFN;
- [ ] ReLU²;
- [ ] residual connections;
- [ ] final norm;
- [ ] tied LM head.

Milestones:

### R4.1 one layer

Compare intermediate tensors:

- normalized hidden;
- Q;
- K;
- V;
- attention output;
- FFN output;
- layer output.

### R4.2 full prompt prefill

Compare final logits.

### R4.3 one-token decode

Compare next-token logits.

Gate:

- top-logit parity within agreed numeric tolerance;
- greedy token parity on fixed prompts;
- no llama.cpp loaded into process.

---

## R5 — KV cache + generation loop

Goal: generate multiple tokens natively.

Tasks:

- [ ] runtime context;
- [ ] per-layer KV cache;
- [ ] prompt prefill;
- [ ] incremental decode;
- [ ] greedy sampler;
- [ ] EOS;
- [ ] context bounds;
- [ ] reset/reuse lifecycle.

Gate:

- [ ] tokenizer parity;
- [ ] first-token parity;
- [ ] 32-token parity;
- [ ] 128-token parity;
- [ ] repeated lifecycle stress;
- [ ] no memory growth across repeated sessions.

Target:

```text
5/5 deterministic prompts exact generated-token parity
```

---

## R6 — AVX2 CPU backend

Goal: make native execution practically useful.

Priority kernels:

1. I2_S x activation dot;
2. dense Q4/Q8 dot;
3. RMSNorm;
4. RoPE;
5. attention;
6. FFN matvec;
7. LM head.

Rules:

- scalar fallback always available;
- runtime CPU feature detection;
- no illegal instruction on older CPUs;
- numerically tested against reference kernel.

First performance gate:

```text
native BitNet decode >= 80% of external reference throughput
RSS <= 110% of external reference RSS
```

Optimization target:

```text
native BitNet decode >= external reference throughput
RSS <= external reference RSS
```

These are engineering targets, not claims until measured.

---

## R7 — Native memory scheduler integration

Goal: make Rudy's runtime genuinely more memory-efficient than a conventional fully resident runtime.

Tasks:

- [ ] connect real decoder tensor handles to residency manager;
- [ ] immutable disk tensor source;
- [ ] bounded RAM tensor cache;
- [ ] layer pin/unpin from actual decoder events;
- [ ] sequential lookahead;
- [ ] stale-layer eviction;
- [ ] prefetch overlap with compute;
- [ ] hard RAM budget;
- [ ] optional VRAM tier;
- [ ] cancellation;
- [ ] short-read/error recovery.

Critical gate:

Demonstrate a model running under a RAM budget smaller than the fully resident decoded working set while producing identical greedy tokens.

Measurements:

- RSS;
- committed memory;
- page faults;
- storage reads;
- cache hit rate;
- prefetch hit rate;
- TTFT;
- decode tok/s;
- p50/p95 token latency.

---

## R8 — LFM3 architecture adapter

Goal: prove Rudy Native Runtime is not BitNet-specific.

Before coding:

- [ ] freeze exact LFM3 model revision;
- [ ] inspect GGUF metadata;
- [ ] inventory every tensor;
- [ ] document exact architecture;
- [ ] identify required operators;
- [ ] identify required quant formats.

Do not assume LFM3 has a Llama graph.

Create:

```text
docs/audits/YYYY-MM-DD-lfm3-native-architecture-contract.md
```

Then implement only required operators.

Possible architecture-specific additions must remain behind the architecture interface, for example:

- convolution;
- gated convolution;
- short-state cache;
- architecture-specific positional handling;
- hybrid attention/state blocks.

Gate:

- tokenizer exact parity;
- logits parity;
- 1-token parity;
- 32-token parity;
- lifecycle;
- memory;
- performance.


---

## R9 — Unified execution planner

Goal: remove architecture-specific duplication.

Represent execution as Rudy-owned operations:

```text
EMBED
NORM
MATMUL
ROPE
ATTENTION
CONV
ACT
RESIDUAL
LM_HEAD
```

Architecture adapter builds a plan. Backend executes the plan.

Benefits:

- CPU/CUDA share model logic;
- scheduler knows future tensor accesses;
- prefetch planner becomes graph-aware;
- easier memory reuse;
- easier profiling;
- easier new architecture support.

Important:

Do not build a highly dynamic graph VM before BitNet + LFM3 reveal the actual abstractions required. Generalize from two proven architectures.

---

## R10 — CUDA backend

Only begin after CPU runtime is certified.

Tasks:

- [ ] backend-neutral tensor device;
- [ ] CUDA allocation;
- [ ] H2D/D2H;
- [ ] async streams;
- [ ] quantized matmul kernels;
- [ ] attention kernels;
- [ ] KV cache on GPU;
- [ ] VRAM budget;
- [ ] spill to RAM;
- [ ] overlap transfer/compute.

Gate:

CPU-only behavior remains unchanged when CUDA is unavailable.

---

## R11 — Serving integration

Expose native runtime through existing Rudy APIs.

Required:

- [ ] native model API;
- [ ] streaming generation;
- [ ] cancellation;
- [ ] request timeout;
- [ ] max-token limits;
- [ ] concurrent sessions;
- [ ] fair scheduler;
- [ ] backpressure;
- [ ] metrics;
- [ ] health endpoint;
- [ ] model warmup.

Suggested API direction:

```rudy
import ai

model = ai.load(
    "model.gguf",
    backend="rudy",
    ram_budget="4GB",
    vram_budget="0GB"
)

for token in model.stream("Halo"):
    print(token)
```

No external backend must be required.

---

# 7. Certification ladder

Every architecture must pass this ladder independently.

## C0 — file safety

- malformed GGUF rejected;
- invalid offsets rejected;
- integer overflow rejected;
- tensor-size overflow rejected.

## C1 — tokenizer

- 100% exact token parity.

## C2 — operator unit tests

- scalar reference;
- SIMD parity;
- edge dimensions;
- NaN/Inf behavior where relevant.

## C3 — intermediate tensors

- selected layer intermediate parity.

## C4 — logits

- top logits and numeric tolerance.

## C5 — deterministic generation

- exact greedy tokens.

## C6 — lifecycle

At least:

```text
load -> generate -> close x 100
```

with no crash or unbounded RSS growth.

## C7 — concurrency

At least:

```text
1 / 2 / 4 / 8 sessions
```

with defined thread budget and no data races.

## C8 — constrained-memory

Run with enforced budgets and prove real eviction/reload.

## C9 — production soak

- multi-hour runtime;
- repeated session churn;
- cancellation;
- malformed requests;
- low-memory behavior.

---

# 8. Memory targets

These are targets to measure, not pre-certified claims.

## BitNet b1.58 2B4T I2_S

Weight file is approximately 1.19 GB.

Desired CPU-only profile:

```text
mmap model                 ~ file-backed
runtime fixed overhead     < 128 MB target
working buffers            bounded/reused
KV cache                   explicit/configurable
RSS                        <= external baseline
```

Stretch target for moderate context:

```text
~1.3–1.7 GB RSS class
```

but actual certification must report measured values.

## LFM3 Q4-class

Expected file class is around ~1 GB.

Target:

- no mandatory full dequantization;
- weights remain quantized/file-backed;
- decoded working tensors are temporary;
- RSS near mapped weights + KV + bounded workspace;
- no duplicate full copy of weights.

The comparison that matters is:

```text
same model
same quant
same prompt
same context
same thread count
same machine
Rudy native vs reference runtime
```

---

# 9. Performance methodology

Never compare different model formats and call one runtime faster.

For each benchmark:

- same GGUF;
- same tokenizer;
- same prompt;
- same generated token count;
- same context size;
- same CPU affinity where possible;
- same number of threads;
- cold load and warm load reported separately.

Record:

- model load time;
- TTFT;
- prompt tokens/sec;
- decode tokens/sec;
- peak RSS;
- steady RSS;
- VRAM;
- storage reads;
- CPU utilization;
- per-token p50/p95 latency.

---

# 10. Proposed source layout

Avoid growing `gguf_pure_inference.c` into a monolith.

Proposed:

```text
include/rudy/ai/native/
    model.h
    runtime.h
    tensor.h
    tokenizer.h
    sampler.h
    kv_cache.h
    arch.h
    backend.h

src/ai/native/
    model.c
    runtime.c
    tensor.c
    tokenizer.c
    sampler.c
    kv_cache.c
    arch_registry.c

src/ai/native/arch/
    bitnet_b158.c
    lfm3.c
    llama_dense.c
    qwen_dense.c

src/ai/native/cpu/
    scalar.c
    avx2.c
    avx512.c
    quant_i2s.c
    quant_q4.c
    attention.c

src/ai/native/cuda/
    backend.c
    quant.c
    attention.c
```

Existing scheduler/residency modules should be reused rather than duplicated.

---

# 11. Migration policy

During migration, Rudy can temporarily expose:

```text
backend="rudy-native"
backend="external-reference"
```

The final objective is for `rudy-native` to be default for certified architectures.

No silent fallback.

If an architecture is unsupported:

```text
UNSUPPORTED_NATIVE_ARCHITECTURE
```

rather than silently loading llama.cpp.

This is critical for proving independence.

---

# 12. Security and reliability requirements

Native model parsing processes untrusted binary files and must be defensive.

Required:

- checked arithmetic;
- file bounds checks;
- tensor bounds checks;
- allocation limits;
- maximum metadata sizes;
- maximum vocabulary size;
- maximum tensor rank;
- maximum context;
- fail-closed unknown quant types;
- no unchecked pointer arithmetic;
- no execution based on arbitrary metadata strings.

Fuzz targets:

- GGUF header parser;
- metadata parser;
- tensor table;
- tokenizer;
- sampler configuration.

---

# 13. Work sequencing

Recommended implementation order:

```text
R0 baseline
   |
R1 real tensors
   |
R2 tokenizer
   |
R3 scalar math
   |
R4 BitNet forward
   |
R5 generation/KV
   |
R6 AVX2
   |
R7 real tiered memory
   |
BitNet native certification
   |
R8 LFM3
   |
R9 unified planner
   |
R10 CUDA
   |
R11 serving/production
```

Do not start LFM3 execution before BitNet native generation is correct.

LFM3 metadata/inventory research can happen in parallel, but implementation must not distract from the first certified model.

---

# 14. Definition of Done

## BitNet Native v1

Complete only when:

- [ ] zero llama.cpp runtime dependency;
- [ ] official BitNet GGUF loads directly;
- [ ] exact tokenizer parity;
- [ ] correct I2_S real tensor execution;
- [ ] deterministic generation parity;
- [ ] lifecycle stress passes;
- [ ] concurrency passes;
- [ ] RAM is measured and bounded;
- [ ] native three-tier scheduler moves real decoder tensors;
- [ ] Release tests remain green;
- [ ] benchmark report published.

## LFM3 Native v1

Complete only when:

- [ ] architecture contract documented;
- [ ] selected official GGUF loads;
- [ ] tokenizer parity;
- [ ] real model graph executes;
- [ ] deterministic generation parity;
- [ ] lifecycle/concurrency passes;
- [ ] memory/performance benchmark published;
- [ ] no llama.cpp runtime dependency.

## Rudy Native Runtime v1

Complete when both BitNet and LFM3 pass certification through the same common runtime interfaces.

That is the point where Rudy can credibly claim it owns a general native inference runtime rather than a single-model prototype.

---

# 15. Immediate next batch

The next implementation batch should be **R0 + R1 only**.

Concrete tasks:

1. Freeze BitNet baseline artifacts and hashes.
2. Add a real immutable tensor registry.
3. Audit `ObjGGUFModel` ownership and tensor metadata.
4. Implement real embedding tensor lookup.
5. Implement real LM-head tensor lookup.
6. Add scalar F32/F16 reference matvec if current helpers cannot consume the exact tensor layout.
7. Create embedding/logit micro-parity tests.
8. Add explicit native-runtime capability status:
   - `metadata_only`
   - `tensor_bound`
   - `forward_ready`
   - `generation_ready`
9. Ensure existing synthetic `ggufModelGeneratePureC` cannot be mistaken for certified real inference.
10. Keep `src/stdlib/builtin_stdlib_io.c` and unrelated dirty work untouched.

R0/R1 completion should end with a commit containing only native-runtime files, tests and documentation.

---

# 16. First engineering principle

The most important rule for this project:

> Rudy must never report a model as supported because it can parse the GGUF metadata. A model is supported only when real weights execute through the native engine and deterministic certification passes.

This distinction prevents the same class of false-positive readiness that the current synthetic pure-inference path could otherwise create.
