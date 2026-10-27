# Talk Package — The Lightest LLM Runtime

*Companion to the four-part blog series. Everything needed to submit and deliver a conference talk.*

**Status:** draft / not yet submitted · Submission and delivery are author actions (per Grand Plan P4-5 acceptance).

---

## Title options

1. **The Lightest LLM Runtime: A Python-Style Language and Model Server in 140K Lines of C11** (recommended)
2. Zero Dependencies, One Executable: Building an LLM Serving Stack in ANSI C11
3. Your Spec Is CPython: Building (and Fuzzing) a Language Runtime in C

## Formats

- **35-minute conference talk** (25 min content + demo + Q&A) — primary
- **20-minute meetup cut** — drop sections 4 and 6
- **Lightning (5 min)** — section 3 + live demo only

## Short abstract (100 words, CFP-ready)

> The heaviest thing about LLM deployment is not the model — it is
> everything around it. This talk walks through a serving stack with no
> Python environment, no wheel hell, and no CUDA toolkit install: a
> Python-style language whose core is 140,000 lines of zero-dependency
> ANSI C11, an OpenAI-compatible HTTP server inside the interpreter, a
> frozen packed model format designed for mmap, and a single 208 KB
> executable that bundles a script. Includes the parts that don't work
> yet — honest benchmark numbers — and the differential fuzzing strategy
> that makes a C runtime defensible.

## Long abstract (250 words)

> LLM inference in production is a Python stack: environments, framework
> wheels, version solvers, and a web framework wrapped around a C++
> backend. RudyLang takes the opposite bet — the entire stack is one
> executable written in ANSI C11 with zero third-party dependencies in
> its core.
>
> This talk is a guided tour of how that works and what it buys. First,
> the distribution thesis: why zero dependencies and a two-command build
> turned out to be the real product feature, and how `rudy build` folds a
> script plus the whole stdlib into one ~208 KB executable. Second, the
> serving layer: an OpenAI-compatible HTTP API (streaming, embeddings,
> multi-model routing, timing-safe API keys) whose entire JSON response
> path is one growable buffer where truncation is structurally
> impossible. Third, the `.rmdl` v1 model format — frozen, fully packed,
> mmap-first — with converters to and from GGUF, MLX, and safetensors.
> Fourth, the numbers, published with an honesty standard: where the
> llama.cpp baseline wins (24 tok/s vs 6.4), and where the native engine
> research is headed. Finally, the correctness story: 221 test suites
> and a ~200-line differential fuzzer that treats CPython as the oracle
> and has caught dictionary-ordering, integer-wraparound, and parsing
> bugs.
>
> Attendees leave with a repeatable recipe: what a zero-dependency C
> runtime buys, what it costs, and how to fuzz a language against its
> reference implementation in an afternoon.

## Outline (35 min)

| # | Beat | Time | Content anchors |
|---|------|------|-----------------|
| 1 | The deployment stack problem | 4 min | the "everything except the model" slide; container sizes |
| 2 | The zero-dependency thesis | 6 min | 140,181 LOC census, 390 files; clone→cmake→run; 208 KB exe (blog part 1) |
| 3 | Inside the VM | 6 min | 153 opcodes, `OP_GET_LOCAL_0..7`, fusion, trace JIT 415→112 ms (blog part 2) |
| 4 | `.rmdl` + `rudy serve` | 6 min | packed format, JsonBuf two-pass builder, endpoint table (blog part 3) |
| 5 | **LIVE DEMO** | 5 min | see script below |
| 6 | The honest numbers | 4 min | tri-benchmark table; publishing losing numbers |
| 7 | Fuzzing against CPython + takeaways | 4 min | 90/90 gate, repro discipline (blog part 4); three takeaways |

## Demo script

1. `git clone && cmake -B build && cmake --build build --config Release` —
   narrate: two commands, zero dependencies (~30–60 s on a prepared
   machine; keep a prebuilt copy as fallback).
2. `rudy build examples/01_hello.rdy -o hello.exe && ./hello.exe` —
   single 208 KB exe, show `ls -l`.
3. `rudy serve models/qwen2.5-0.5b-instruct-q4_k_m.gguf --port 8000` in a
   background terminal; from another terminal:
   `curl -s localhost:8000/v1/chat/completions -d '{"model":"qwen2.5-0.5b-instruct-q4_k_m","messages":[{"role":"user","content":"Why is C still everywhere?"}]}'`
   — then break it on purpose: request an unknown model name, show the
   structured JSON error envelope (the truncation-impossible builder).
4. `python tools/dev/fuzz_parity_p36.py` — the no-args gate, live; point
   at the seed discipline ("every failure is an artifact we can commit").

## Three takeaways

1. Zero dependencies is a distribution strategy: it turns onboarding,
   auditing, signing, and edge deployment into file operations.
2. Specialize the top of the distribution and keep one generic truth —
   opcode specialization, fusion, and a guarded trace JIT can coexist
   with a clean interpreter core.
3. When your spec is a reference implementation, fuzz against it; pin
   every failure as a committed repro.

## Speaker bio (draft)

Author of RudyLang, a Python-inspired language and AI runtime written
from scratch in ANSI C11 (~140K lines: bytecode VM, trace JIT, tensor
engine, GGUF/`.rmdl` serving). Interested in language implementation,
differential testing, and the edge end of the deployment spectrum.

## Submission tracker

| Venue type | Examples | Status | Notes |
|-----------|----------|--------|-------|
| Systems/PL conferences | FOSDEM (devroom), PLDI-adjacent workshops, Code Europe | not submitted | 35-min slot; sections 1–7 |
| C/C++ community events | Meeting C++, C++Now (adjacent), local C meetups | not submitted | emphasize parts 1–2 |
| AI-infra meetups | local MLOps/edge AI groups | not submitted | emphasize parts 3–4; demo-first |
| Podcasts | aggregate/defrag-style, PL podcast | not pitched | 45–60 min; blog series as prep material |

## Companion material

The four posts under `blog/` serve as the written record of the talk's
content and can be cross-posted on publication of the talk announcement;
slides should reuse the benchmark tables verbatim (with their sources)
rather than re-typing numbers.
Slides are drafted: `blog/talk-slides.md` (Marp format — render with
`marp blog/talk-slides.md -o talk.html`, PDF via `-o talk.pdf`). The deck
reuses the committed benchmark tables verbatim, as this section prescribes.
