# RudyLang — Grand Plan Checklist & Evidence Register

**Status:** Living execution checklist — last reviewed **28 October 2026**.
**Scope:** RudyLang core/runtime, local AI, developer tooling, releases, and maintainership.
**Base audited:** `master` at `2dba5f6` (plus current local validation).
**Historical plan:** [Original 12-month Grand Plan](docs/archive/GRAND_PLAN_2026-10-28_before_checklist.md) — preserved byte-for-byte, including Phase 4 Task 47.
**Maintainer:** [Rudy Hermawan](MAINTAINERS.md) · [@RudyCity](https://github.com/RudyCity) · <hrudy715@gmail.com>.

> **Rule:** A checked task means its **acceptance criteria** have supporting evidence, not merely that code or a document exists. A task with implemented components but no full proof remains unchecked. Historic reported measurements are labeled *historical*; they must not be presented as fresh CI passes. Do not make up passing test results, release signatures, third-party publications, or 32B/70B inference results.

## 1. How to maintain this checklist

- `[x]` = full specified acceptance demonstrated; `[ ]` = open, including partly implemented work. Each task records both **existing evidence** and **missing proof / next action**.
- A source file, design note, or CI YAML is *implementation evidence*, **not** proof that the behavior passed. Every closure should link its reproducible command/test, output artifact, commit/PR, date, and environment (OS/CPU/GPU).
- An issue that is blocked externally remains **open**, with a named blocker. Recheck after the blocker clears; do not mark it complete just because the local build works.
- Keep the original IDs (`P1-0` … `P4-5`) stable. Add new scope only with a clear north-star justification or an RFC. Update `GRAND_PLAN.md` and corresponding authoritative docs in the same change.
- Treat any line with a path as a navigable evidence pointer, **not automatically a validated result**. Older numbers retained in the [historical plan](docs/archive/GRAND_PLAN_2026-10-28_before_checklist.md) are archival context.

### North stars and boundaries

1. **T1 — Fast Python-like language:** C11 core, bytecode VM, reliable GC, measurable compiler/JIT performance, correct Python-style semantics.
2. **T2 — Lightweight local AI:** GGUF/RMDL, GPU/CPU fallback, OpenAI-compatible serving, quantization, reproducible evidence, distributable runtime.
3. **T3 — Best-effort ecosystem:** new web/database/polyglot/mobile feature expansion is **not a committed objective** unless approved separately. See [SUPPORT.md](SUPPORT.md).

## 2. Current verification snapshot

| Signal | Observed evidence | Interpretation |
|---|---|---|
| Branch / history | `master` at `2dba5f6` when reviewed | Snapshot, not a frozen release tag |
| LSP | `./build/Release/rudy.exe lsp --selftest` → **27/27 pass** (28 Oct 2026) | Local selftest only |
| DAP | `./build/Release/rudy.exe dap --selftest` → **10/10 pass** (28 Oct 2026) | Local selftest; VSIX install is a separate gate |
| JIT | `./build/Release/rudy_test.exe --filter=testTraceJitSuite` → **1/1 pass** (28 Oct 2026) | Local focused suite; older ASan/stress history in archived plan |
| Workspace hygiene | `python tools/dev/cleanup_root_artifacts.py` discovered **10 generated candidates after testing** | Cleanup is available, but auto-clean after every suite has not been demonstrated |
| README | `wc -l README.md` → **179** | Target in P3-4 was ~150 lines; update or explicitly rebaseline this target |
| Release | GitHub Releases lists **v7.256.1**, dated 23 Oct 2026 | Does not prove a clean-machine install or two minor releases |
| CI / auto-versioning | [CI run 40587049707](https://github.com/RudyCity/rudy-lang/actions/runs/40587049707) and [Auto-bump 40587049726](https://github.com/RudyCity/rudy-lang/actions/runs/40587049726) | **Blocked before execution** by GitHub billing/spending limit; zero steps ran; **not a demonstrated source/test failure** |
| Large-model certification | [docs/EDGE_AI_RUNTIME.md](docs/EDGE_AI_RUNTIME.md), [certifier](tools/dev/certify_large_gguf.py) | 0.5B inference and experimental tier migration demonstrated; **real 32B/70B weights and physically small-RAM device certification not completed** |

**Critical dependency:** Resolve GitHub account Actions billing/spending-limit issue, then rerun full CI, the nightly benchmark, differential fuzzing, and version-bump workflows. Until then, remote gates are **blocked**, not green.

## 3. Execution priority — take these in order

### P0 · Restore trust in delivery

- [ ] **A. Unblock hosted GitHub Actions.** Check account billing/spending limits, then rerun CI, version-sync, Auto-bump, benchmarks, fuzz and release dry run. **Evidence required:** successful job URLs with actual steps/logs; do **not** change application code merely to hide the billing problem.
- [ ] **B. Eliminate package-registry false-positive success.** Audit [`src/tooling/pkg_registry.c`](src/tooling/pkg_registry.c): `pkgPublishPackage` currently emits a success-looking upload message. Require real remote artifact upload confirmation/hash verification, or explicitly fail with `NOT_IMPLEMENTED`. Add a negative test and real publish→install→lock→offline roundtrip.
- [ ] **C. Re-establish runnable green project gates.** A local targeted test is not a substitute for full ASan/LSan, fuzz parity, Windows+Linux CI, and clean-artifact tests. Capture commands, versions, logs and checksums.

### P1 · Ship the two flagship systems

- [ ] **D. Close P2 serve/release/quantization gates.** Test HTTP disconnect/oversize/parser fuzz, clean Windows install, multi-dtype load→serve→stream→embeddings, repeatable published tri-benchmark.
- [ ] **E. Close P1 VM correctness/performance gaps.** Per-site attribute inline cache, true hidden-class transitions or a formally approved descoping decision, local performance A/B and nightly negative-control gate.
- [ ] **F. Edge AI: certify rather than infer from tiny-model smoke tests.** Acquire complete licensed GGUFs and test **32B and 70B** with [strict certification](tools/dev/certify_large_gguf.py); quantify actual RAM, VRAM, storage I/O, tok/s, and latency on genuine low-physical-RAM hardware. GPU/CPU **model reload at a token boundary is not** fine-grained VRAM↔RAM↔NVMe tensor eviction.

### P2 · Adoption and sustainability

- [ ] **G. Close workflow and distribution governance.** Verify signed artifacts, two versioned minor releases through the new pipeline, stable-channel recovery process, two accepted RFCs and staffed stdlib/tooling maintainer charters.
- [ ] **H. Publish technical writing and perform the public talk.** Drafts are present; external URLs and delivered-event evidence are still required.

---

## 4. Phase 1 — Core hardening & VM velocity

**Exit gate:** all P1 acceptance criteria green or formally descoped in an RFC, with fresh benchmark/parity/sanitizer proof and a working regression gate. **Current exit: OPEN.**

- [ ] **P1-0 · Repository hygiene and test cleanup** (S)
  - **Already implemented:** [repo layout](docs/repository-layout.md), [archive-based cleanup tool](tools/dev/cleanup_root_artifacts.py), ignored build artifacts, historical root tests moved under `tests/regressions/legacy_root/`. Earlier cleanup archived 71 local artifacts.
  - **Still to prove:** after a complete test run, root is automatically clean *without manual intervention*; classify current 10 generated candidates, ensure no tracked code/user data is moved, and record `git status --porcelain`. Integrate cleanup into the intended runner lifecycle if safe.
  - **Acceptance:** repeat full test → automatic cleanup → clean tracked tree, with a dry-run and reversible manifest.

- [ ] **P1-1 · Reference benchmarks and reproducible baselines** (M)
  - **Already implemented:** [`benchmarks/run.py`](benchmarks/run.py), [bench procedures](benchmarks/README.md), [baseline JSON](benchmarks/results/baseline.json), recorded per-run JSON under `benchmarks/results/`.
  - **Still to prove:** rerun on current `master` twice, capture variance/hardware/build hash, and compare against CPython on the same machine.
  - **Acceptance:** one documented command produces comparable, stable, attributable JSON evidence.

- [ ] **P1-2 · Nightly performance regression gate** (M)
  - **Already implemented:** [`.github/workflows/bench.yml`](.github/workflows/bench.yml), baseline comparison integrated in the harness.
  - **Still to prove:** reenable Actions and inject a *temporary deliberate slowdown*; demonstrate the scheduled gate detects it and restores the baseline afterward.
  - **Acceptance:** actual workflow URL showing a genuine failing negative control, then a passing restored run.

- [ ] **P1-3 · Monomorphic cache at method and attribute call sites** (L)
  - **Already implemented:** generation-guarded method cache in [`src/runtime/vm_call.c`](src/runtime/vm_call.c); OOP [bench evidence](benchmarks/README.md).
  - **Still to prove:** audit every attribute and invocation site; implement shape/version-guarded attribute IC or explicitly document why a measured fast inline scan is superior for specific paths; test invalidation and polymorphic miss fallback.
  - **Acceptance:** representative OOP A/B, no semantic regression, [opcode docs](docs/opcodes.md) reconciled.

- [ ] **P1-4 · Hidden classes / instance shapes** (XL)
  - **Already implemented:** *shapes-lite* exact-fit instance arrays and dictionary fallback documented in [`benchmarks/README.md`](benchmarks/README.md).
  - **Still to prove:** original proposal required a shared transition tree, offset guards, and stress-GC-tested lifetime behavior; current shapes-lite is **not equivalent**. Implement or formally descope via [RFC](rfcs/README.md).
  - **Acceptance:** OOP/`__slots__`/`__dict__`/inheritance/bridge parity and GC stress with measured advantage.

- [ ] **P1-5 · CPython differential semantic fuzzing** (L)
  - **Already implemented:** [`fuzz/differential/`](fuzz/differential/), [nightly workflow](.github/workflows/fuzz.yml), local [`tools/dev/fuzz_parity_p36.py`](tools/dev/fuzz_parity_p36.py).
  - **Still to prove:** fresh CI nightly runs and triaged mismatch regressions across edge cases; hosted Actions is currently blocked.
  - **Acceptance:** reproducible parity report, failing cases committed as tests, successful recurring real runner logs.

- [ ] **P1-6 · Permanent LeakSanitizer enforcement** (L)
  - **Already implemented:** LSan options, CPython-specific suppressions, sanitizer steps in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) and [`fuzz/lsan.supp`](fuzz/lsan.supp).
  - **Still to prove:** current full suite and examples leak-clean with only reviewed suppressions, including CI, not merely one historical ASan pass.
  - **Acceptance:** blocking LSan CI jobs green, documented suppressions and no expired waiver.

- [ ] **P1-7 · Fast-path audit for strings and collections** (M)
  - **Already implemented:** [benchmarks](benchmarks/README.md) include string concatenation, dictionary churn and OOP performance; original issue history lives in [known issues](benchmarks/KNOWN-ISSUES.md).
  - **Still to prove:** current string/list/dict profiles, targeted improvement or documented optimality, and before/after correctness/parity.
  - **Acceptance:** repeatable A/B with no semantic regression.

## 5. Phase 2 — Local LLM runtime flagship

**Exit gate:** CUDA/CPU fallback, documented and validated model format, hardened server, clean-machine install, tri-benchmark, and supported quantization formats tested in serving. **Current exit: OPEN.**

- [ ] **P2-1 · cuBLAS GEMM + fallback** (M)
  - **Already implemented:** CUDA source in [`src/cuda/rudy_cuda.cu`](src/cuda/rudy_cuda.cu); [cuBLAS repro](benchmarks/repro_p21_cublas.rdy), documented benchmark in [`benchmarks/README.md`](benchmarks/README.md).
  - **Still to prove:** re-run A/B on reference GPU, force fallback (`RUDY_NO_CUBLAS=1`) and confirm toolkit-less operation.
  - **Acceptance:** same numeric outputs and measured cuBLAS benefit, no fallback crash.

- [ ] **P2-2 · VM matrix operator uses correct GPU policy** (M)
  - **Already implemented:** native VM/tensor dispatch surfaces, [matrix repro](benchmarks/repro_p22_cublas_f64.rdy).
  - **Still to prove:** current `@` operator correctness, GPU-resident behavior, crossover measurements and CPU fallback.
  - **Acceptance:** examples and autograd paths retain semantics under both backends.

- [ ] **P2-3 · Freeze native `.rmdl` format** (M)
  - **Already implemented:** [format specification](docs/rmdl-spec.md), [roundtrip repro](benchmarks/repro_p23_rmdl_roundtrip.rdy), native load/export.
  - **Still to prove:** fresh CI roundtrip and incompatible-version rejection on real small models. **Corrected criterion:** GGUF K-quant → RMDL → GGUF is **not generally bit-stable**; validate structural parity and target-precision numerical tolerances as specified in the format doc.
  - **Acceptance:** version contract enforced and CI roundtrip evidence matches published limitations.

- [ ] **P2-4 · Harden `rudy serve`** (L)
  - **Already implemented:** shared growable response builder, request-body caps and `/health` path in [`src/ai/ai_serving.c`](src/ai/ai_serving.c).
  - **Still to prove:** parser fuzz target with pure parse seam, abrupt disconnect/oversize/timeout chaos, JSON schema validity and graceful shutdown under pressure.
  - **Acceptance:** scripted abuse suite passes; no truncation, invalid JSON, leaked sockets or hanging server.

- [ ] **P2-5 · Portable distribution and clean-machine test** (M)
  - **Already implemented:** [release workflow](.github/workflows/release.yml), [build instructions](docs/build.md), GitHub release **v7.256.1**.
  - **Still to prove:** install on a **fresh Windows VM**, run a local GGUF prompt and live `rudy serve` from an arbitrary directory, inventory required CUDA DLLs and licenses; record stopwatch and artifact digest.
  - **Acceptance:** one published, verifiable copy-paste guide succeeds without source checkout.

- [ ] **P2-6 · Published tri-benchmark and demo** (M)
  - **Already implemented:** [tri-benchmark report](benchmarks/benchmark_report_tri_biological.md), [benchmark scripts](benchmarks/README.md), [technical story draft](blog/03-the-lightest-llm-runtime.md).
  - **Still to prove:** release-artifact GGUF/RMDL/RASM comparison with raw reproducible data, model hashes, warm/cold methodology, device/driver identity, and independent reproduction.
  - **Acceptance:** a third party can rerun report from documented inputs; no unmeasured performance claim.

- [ ] **P2-7 · Quantization-to-serving coverage** (L)
  - **Already implemented:** quantization and GGUF interfaces in `src/ai/` with individual tests.
  - **Still to prove:** every *advertised* supported dtype through real load → serve → stream → embeddings, checking response lengths, shapes, non-finite sanitization and fallback.
  - **Acceptance:** automated per-dtype matrix; unsupported dtypes explicitly rejected, not falsely advertised.

- [ ] **P2-2c/d/e · GPU tensor residency and bounded eviction** (M, early feature)
  - **Already implemented:** opt-in residency policy, budget and fallbacks documented in [archived plan `5.8](docs/archive/GRAND_PLAN_2026-10-28_before_checklist.md); repros under `benchmarks/repro_p22{c,d,e}*`.
  - **Still to prove:** current device A/B correctness, VRAM-budget eviction plus host mirror coherence and GC safety on the reference GPU.
  - **Acceptance:** signed-off run artifacts comparing opt-in and off-mode semantics on the same commit.

- [ ] **P2-E · Experimental Edge AI tiered GGUF, 32B/70B certification** (new explicit tracking)
  - **Already implemented:** [runtime notes](docs/EDGE_AI_RUNTIME.md), [edge smoke tests](tools/dev/verify_edge_ai.py), [hard process limit harness](tools/dev/verify_edge_job_limit.py), [strict 32B/70B certifier](tools/dev/certify_large_gguf.py), [opt-in model downloader](tools/dev/download_and_certify_large_gguf.py). M1/M2 now provide standalone budget/residency metadata in [`rudy_tier_budget.c`](src/ai/rudy_tier_budget.c) and [`rudy_tensor_residency.c`](src/ai/rudy_tensor_residency.c), including cross-thread locking, owner tokens, pinning and generation-safe eviction. M3 adds a bounded priority transfer state machine, cooperative mid-copy cancellation, shared SHA-256 primitives, chunked 64-bit file-to-RAM cold-page prefetch, a cross-platform managed worker pool, OS mmap/page-prefetch, and an injectable CUDA H2D/D2H adapter backed by the existing cudaAutograd runtime. Dedicated CUDA rollback tests and the hardware CUDA autograd suite pass. M4 now has an opt-in, per-model, fail-closed llama scheduler capability bridge with stable tensor-inventory IDs and model-info diagnostics; the current stock llama DLL correctly reports `abi_unavailable`. Rudy now also has an independent GGUF tensor-table inventory fallback (`inventory_only`) with validated file offsets/layer IDs; a bounded per-layer file-range prefetch planner is implemented, and an independent GGUF layer cache now performs real mmap/disk -> RAM transfer with SHA-256-before-commit, hard RAM budgets, managed workers and RAM -> immutable-disk eviction. A sequential layer policy now pins the active independent-cache layer, prefetches bounded lookahead layers and evicts stale layers as RAM is reused. A real Qwen2.5-0.5B GGUF probe (SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`) passes 4/8/64 MiB bounded-cache runs with SHA-256-before-commit and full eviction evidence in `docs/audits/2026-10-30-rudy-real-0.5b-layer-cache-verification.md`. This proves file-backed movement and scheduler policy behavior, but backend llama/ggml tensor movement is still **not yet** wired into decoder scheduling.
  - **Evidence scope:** real **0.5B** CPU/GPU inference, token-boundary state checkpoint+reload, GPU↔CPU changes, mmap, Q8 KV, and Windows **process** memory limits; **not** genuine physical-low-RAM model-large execution.
  - **Still to prove:** complete licensed 32B and 70B weights, actual inference on a small-physical-RAM device, cold storage I/O, throughput, failure recovery, and whether a true **per-layer tensor scheduler** (not model reload and OS paging) is practical.
  - **Acceptance:** certifier reports linked with full weights/checksums/hardware data and explicit fail/pass criteria. Until then: **NOT CERTIFIED**.

## 6. Phase 3 — Ecosystem and tooling

**Exit gate:** JIT, registry, debugger/editor, docs and support tiers complete. **Current exit: OPEN** (especially registry, VSIX install, and docs acceptance).

- [x] **P3-1 · Trace JIT v1 / guard + kill switch** (XL)
  - **Evidence:** [`src/runtime/jit.c`](src/runtime/jit.c), [targeted test](tests/test_suite_trace_jit.c), [historic sanitizer/stress investigation](docs/archive/GRAND_PLAN_2026-10-28_before_checklist.md). **Fresh local:** `rudy_test.exe --filter=testTraceJitSuite` **1/1 PASS** on 28 Oct 2026; historic ASan/stress findings recorded separately.
  - **Boundary:** only supported arithmetic/loop traces; cross-frame calls/collections/exception edges remain later scopes. Current remote CI health is a **separate blocker**, not proof this feature failed.

- [ ] **P3-2 · Real package registry and reproducible lockfiles** (L)
  - **Already implemented:** [`src/tooling/pkg_manager.c`](src/tooling/pkg_manager.c), [`pkg_registry.c`](src/tooling/pkg_registry.c), [package docs](docs/package-manager.md).
  - **Critical gap:** registry `publish` currently prints a success-like line; this **does not prove a real upload**. No verified clean-directory publish→install→lock→offline-cache roundtrip or corruption rejection.
  - **Acceptance:** verified tarball upload/download SHA256, deterministic lockfile re-install, safe error handling and negative tests.

- [ ] **P3-3 · LSP + VS Code + DAP** (L)
  - **Already implemented:** [editor bridge](editors/vscode/), [DAP session harness](tools/dev/dap_session_test.py), [VSIX packager](tools/dev/make_vsix.py), [LSP](docs/lsp.md)/[DAP](docs/debugger.md) guides.
  - **Fresh local proof:** `rudy.exe lsp --selftest` **27/27**, `rudy.exe dap --selftest` **10/10** (28 Oct 2026).
  - **Still to prove:** fresh VSIX install in actual VS Code, breakpoint session end-to-end after installation, diagnostics on historical compiler crash class.
  - **Acceptance:** packaged extension installed and integration smoke passed, not only protocol selftests.

- [ ] **P3-4 · Documentation and navigation** (S/M)
  - **Already implemented:** [FEATURES.md](FEATURES.md), [docs index](docs/README.md), [historical showcase](docs/showcase.md), [design inspirations](docs/inspirations.md).
  - **Current gap:** README is **179 lines** (28 Oct 2026), versus original ~150-line acceptance. Either shrink it or revise this size gate deliberately; audit all relative links and `rudy skills` references.
  - **Acceptance:** navigable docs, current links, explicit feature support and an approved/readable README length target.

- [x] **P3-5 · Declared support tiers** (S)
  - **Evidence:** [SUPPORT.md](SUPPORT.md) defines T1/T2/T3; [CONTRIBUTING.md](CONTRIBUTING.md), issue templates and [CI tier comments](.github/workflows/ci.yml) link the policy.
  - **Acceptance achieved (documentation/policy):** tiers and their CI intent are published. Successful hosted execution remains under global CI blocker above.

## 7. Phase 4 — Community and sustainability

**Exit gate:** RFCs exercised, staffed maintainership, verified signed releases, operational release train, externally published educational work. **Current exit: OPEN.**

- [ ] **P4-1 · RFC policy in active use** (S)
  - **Already implemented:** [RFC process](rfcs/README.md), [template](rfcs/0000-rfc-template.md), [first implemented RFC](rfcs/0001-linear-string-accumulation.md).
  - **Still to prove:** the original acceptance asks for **two real RFC-governed changes**; only one is evidenced here.
  - **Acceptance:** at least two indexed and merged, with code/tests/documentation aligned.

- [ ] **P4-2 · Two active co-maintainers** (M)
  - **Already implemented:** [MAINTAINERS.md](MAINTAINERS.md), [onboarding](docs/onboarding.md), [good-first queue](GOOD_FIRST_ISSUES.md), [label taxonomy](.github/labels.yml).
  - **Still to prove:** named/consenting leads for **stdlib** and **tooling**, each with a successful non-author merge per quarter. A charter is not proof of recruitment.
  - **Acceptance:** PR links and charter-specific merge activity.

- [ ] **P4-3 · Security and signed distribution** (M)
  - **Already implemented:** [security policy](SECURITY.md), [.rmdl non-exec test](tests/test_suite_rmdl_noexec.c), [nightly fuzz workflow](.github/workflows/fuzz.yml), hash-based release checks.
  - **Still to prove:** real signature verification on published release assets; HTTP parser fuzz seam/corpus; fresh scheduled runners after billing recovery.
  - **Acceptance:** released signed artifacts + external verifier instructions and genuine safety-test logs.

- [ ] **P4-4 · Release train / versioning** (M)
  - **Already implemented:** [versioning policy](docs/versioning.md), [git-cliff](cliff.toml), [version bump workflow](.github/workflows/version-bump.yml), [release workflow](.github/workflows/release.yml).
  - **Still to prove:** **two consecutive minor releases** created from the automated pipeline with no manual changelog edits and stable-channel backport/recovery evidence. Current Actions auto-bump jobs are blocked by billing.
  - **Acceptance:** two release URLs, artifact hashes/signatures, green workflow links, repeatable rollback.

- [ ] **P4-5 · Technical blog series and live presentation** (M)
  - **Already implemented:** [four article drafts](blog/README.md) and [talk package](blog/talk-package.md), committed in `2dba5f6` (Task 47).
  - **Still to prove:** articles actually published to public destinations, one delivered talk/podcast, and a record of directional adoption/contributor inquiries.
  - **Acceptance:** external URLs, event/talk recording or organizer confirmation, and an adoption review. **Drafts are not publications.**

## 8. Phase gates: one place to decide what ships

### Gate A — VM / core

- [ ] Repeatable fresh benchmark results; baseline comparison and deliberate regression caught by CI.
- [ ] Attributed method/attribute access performance with complete or formally descoped hidden classes.
- [ ] CPython semantic-parity regression corpus and actual scheduled fuzz output.
- [ ] Full current sanitizer suite green; cleanup leaves repository root reproducibly clean.

### Gate B — Local AI / serving

- [ ] GPU/cuBLAS and toolkit-less fallback agree numerically; performance evidence includes hardware/build.
- [ ] `.rmdl` format version rules, conversion tolerances and small-model roundtrip in CI.
- [ ] Serving chaos/parser fuzz green and every advertised quantized dtype end-to-end.
- [ ] Signed portable artifacts tested on a pristine machine with published GGUF/RMDL/RASM benchmark.
- [ ] If marketing 32B/70B or tri-tier streaming: **genuine weights, physical RAM constraint, measured I/O, and strict certifier report**, not mmap/metadata-only claims.

### Gate C — Tooling / ecosystem

- [x] Trace JIT v1 local focused regression with kill switch and historic stress evidence.
- [ ] Published, validated registry artifacts and deterministic install-from-lock.
- [ ] VS Code packaged extension installed and DAP/LSP used against a real project.
- [ ] Documentation and current examples match advertised support tiers.

### Gate D — Adoption / release quality

- [ ] Two implemented RFCs and genuine staffed co-maintainer contributions.
- [ ] Signed, independently verifiable release artifacts and two automated minor releases.
- [ ] Public four-post series plus delivered talk/podcast; adoption summary recorded.

## 9. Verification commands and evidence format

Run from repository root using the correct toolchain. Save logs under `build/reports/` (generated files, not repository root).

```powershell
# Core build and focused tests (Windows)
cmake --build build --config Release --target rudy rudy_test -- /m:1 /v:minimal
./build/Release/rudy_test.exe --filter=testTraceJitSuite
./build/Release/rudy_test.exe --filter=testOnnxEngineSubsystem
./build/Release/rudy.exe lsp --selftest
./build/Release/rudy.exe dap --selftest

# Baseline: record commit/hardware plus two consistent runs
python benchmarks/run.py --rudy build/Release/rudy.exe --quick

# Developer hygiene (dry-run then explicit archival)
python tools/dev/cleanup_root_artifacts.py
python tools/dev/cleanup_root_artifacts.py --apply

# Experimental Edge AI: only with matching native backend and real model
python tools/dev/verify_edge_ai.py --run-real --cuda-tiered --adaptive-passes --token-migration --pressure-migration --kv-cache-q8 --windows-job

# Large-model tests REQUIRE complete weights; never count header samples
python tools/dev/download_and_certify_large_gguf.py --family 32B
python tools/dev/download_and_certify_large_gguf.py --family 70B
```

**Evidence record template** (one per task/gate; store supporting log/checksum under `build/reports/`, then link a committed summary or CI artifact):

| Field | Required content |
|---|---|
| Task ID and criterion | e.g. `P2-4 / oversized request returns 413 without server death` |
| Commit + build identity | SHA, OS, compiler, flags, native DLL revision |
| Command / CI URL | exact invocation and GitHub Actions run/job URL |
| Input / fixture | model SHA256, fixture file, reproducible test seed |
| Output | actual counts, exit code, errors, timing, resource peaks |
| Outcome | `PASS`, `FAIL` or `BLOCKED` with explicit reason |
| Reviewer/date | named reviewer and calendar date; never infer ownership |

## 10. Risk and decision register

| Priority | Risk / mismatch | Decision or next action |
|---|---|---|
| **P0** | Hosted CI fails before running due to GitHub billing/spending limit | User/account administrator resolves billing, then CI rerun. A local test cannot cure this. |
| **P0** | Registry upload may report success without verified remote artifact | Fail closed until a real registry API/commit and receipt are implemented and tested. |
| **P1** | CUDA backend ABI and experimental token migration differ from shipping DLL | Require matching `RUDY_LLAMA_DLL`; performance/state correctness matrix before wider default rollout. |
| **P1** | Large-model mmap is called 'three-tier streaming' without tensor eviction evidence | Keep experimental labeling; require actual VRAM/RAM/NVMe metrics and real 32B/70B tests. |
| **P1** | Original `.rmdl` roundtrip statement implied universal bit-stability | Keep structural/numeric-tolerance criteria aligned to [RMDL spec](docs/rmdl-spec.md). |
| **P1** | 179-line README exceeds old ~150-line target | Trim or revise measurable gate, preserving discoverability and attribution. |
| **P2** | Community charter exists but co-maintainers or external publications may not | Track actual PRs, public articles, events; distinguish authored draft from delivered outcome. |

## 11. Weekly review protocol

1. Confirm current `master` SHA and whether other agents have uncommitted work; never overwrite their files.
2. Rerun the smallest relevant gate plus the focused regression. Record the real result, not an expectation.
3. For each touched ID, update its checkbox, evidence link, missing acceptance, owner and blocker.
4. If an original scope is invalid or no longer desirable (for example universal bit-stable GGUF conversion), document a reasoned change in an RFC; do not silently check it off.
5. Close a phase only when **every** required gate above is checked or formally approved for descoping.
6. Preserve historical task narratives in the [archive](docs/archive/GRAND_PLAN_2026-10-28_before_checklist.md). Keep this primary plan short enough to drive actual work.

*Status as of 28 Oct 2026: concentrated progress across all phases; most phase exit criteria remain **open** or **externally blocked**. That distinction is intentional.*
