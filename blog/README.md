# The Rudy Blog — Design Documentation in Public

Home of the RudyLang technical blog series. These posts double as design
documentation: every claim is anchored to an authoritative in-repo source
(a `docs/` reference, a benchmark report, or the code itself), so each post
can be read as a guided tour and checked line by line.

## Series: *Building a Language and an LLM Runtime in C11*

| # | Post | One-line thesis |
|---|------|-----------------|
| 1 | [Why ANSI C in 2026](01-why-ansi-c-in-2026.md) | Zero dependencies is a distribution strategy, not nostalgia. |
| 2 | [Anatomy of the Specialized Opcode VM](02-anatomy-of-the-specialized-opcode-vm.md) | Specialize the top of the distribution, fuse the hot pairs, JIT the loops — with measured baselines. |
| 3 | [The Lightest LLM Runtime](03-the-lightest-llm-runtime.md) | A frozen model format, an OpenAI-compatible server, and one exe — with honest benchmark numbers. |
| 4 | [Fuzzing a Language Against CPython](04-fuzzing-a-language-against-cpython.md) | When your spec is "what CPython does", CPython is your oracle. The harness is 200 lines. |

Plus the companion [talk package](talk-package.md): a CFP-ready 35-minute
conference talk with demo script and submission tracker.

## Status

**Draft / unpublished.** The posts are complete and fact-checked against the
repository as of October 2026. Publication (project blog + cross-posting to
venues where C and PL practitioners actually read) and talk submission are
author actions — tracked in `talk-package.md`.

## Editorial rules

1. **Doc wins.** Where a post and a `docs/` reference disagree, the reference
   wins and the post gets fixed — same rule as `docs/opcodes.md`.
2. **No number without a source.** Every figure links to the file or benchmark
   report that measured it. Claims that came from `grep` say so.
3. **Honesty over marketing.** Losing numbers get published too (see the
   native-RMDL throughput in post 3). The repo's own benchmark standard is
   "absolute engineering honesty" — the blog inherits it.
4. **Reproducible.** Any reader with a compiler should be able to verify the
   load-bearing claims with `cmake` + `benchmarks/run.py` +
   `tools/dev/fuzz_parity_p36.py`.
