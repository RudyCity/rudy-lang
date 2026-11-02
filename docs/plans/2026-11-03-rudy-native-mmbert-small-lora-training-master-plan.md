# Rudy Lang — Native mmBERT-small LoRA Training Master Plan (Senopati RGS Q15)

> **Tanggal:** 2026-11-03 (Asia/Jakarta)  
> **Workspace:** `G:\project\rudy-lang` · branch `master` · HEAD saat audit `1355a668cbea55a40d5810693d0d6112c166788b`  
> **Status:** **PLAN / NOT IMPLEMENTED / RELEASE NO-GO** — penelitian dan implementasi penuh native mmBERT LoRA **belum** dibuktikan  
> **Use case pertama:** Senopati RGS **Q15**, di `G:\project\cika\apps\smartseller_senopati_rgs_rlcd`  
> **Scope:** **Rudy-native model loading, encoder forward, automatic differentiation, LoRA training, optimizer, checkpoint export, benchmark.** BUKAN router, scanner, Q16, Smart Seller production, atau optimasi LFM3 R8-E31–E38.
>
> **Git hygiene:** gunakan worktree/branch aktif; jangan membuat worktree baru, reset, stash, menghapus file, merapikan pekerjaan orang lain, atau memasukkan artefak model besar ke Git. Ada perubahan lain di repo saat audit; stage/commit hanya file yang menjadi scope eksplisit.

## 0. Keputusan teknis

**Bangun native ModernBERT/mmBERT encoder-training path sebagai pengembangan Rudy Lang; gunakan PyTorch+Hugging Face PEFT *hanya sebagai oracle offline* untuk membandingkan tensor, gradien, optimizer step, dan format checkpoint.** Hasil training utama harus dihasilkan runtime Rudy—bukan menjalankan Python PEFT/Transformers dari Rudy, bukan Ollama, llama.cpp, vLLM, atau membungkus subprocess sebagai implementasi palsu.

Rudy **sudah** memiliki sejumlah blok bangunan autograd/LoRA, maka implementasi harus **memperluas dan menguji** fitur yang ada sebelum membuat subsystem pengganti.

**MVP:** muat mmBERT-small + Q15-U, jalankan forward encoder 22 layer dan 11 heads native, pasang LoRA rank 8 pada `layers.18..21.attn.Wqkv` + `Wo`, lakukan real backward dan optimizer step di Rudy, simpan adapter dan baca ulang, lalu tes kesetaraan dengan oracle independen.

**Nonnegotiable:** lebih baik gagal jujur sebagai experimental/no-go daripada mengklaim “native LoRA mmBERT” dari tensor dummy atau example Qwen yang tidak menjalankan encoder 22 layer.

## 1. Audit repo saat plan dibuat — reuse vs gap

| Komponen | Bukti nyata di Rudy | Gap untuk mmBERT Q15 |
|---|---|---|
| Reverse-mode autograd C11 | `docs/autograd.md`; `include/rudy/ai/autograd.h`, `src/ai/autograd{,_engine,_ops}.c` | Belum diverifikasi seluruh VJP ModernBERT termasuk packed QKV, RoPE, local/global attention, GLU, padding/unpadding, masked softmax, pre-norm residual, head token-attention |
| CUDA autograd | `include/rudy/ai/cuda_autograd.h`; CUDA forward/backward, AdamW, SDPA/RoPE declarations | Uji gradien **nyata** di RTX 3070 Ti untuk complete BERT graph; deklarasi/API tidak cukup untuk klaim end-to-end |
| LoRA generic | `docs/nn.md`, `torch.nn.LoRALinear`, `examples/50_qwen_lora_100k_finetune.rdy` | Contoh Qwen pakai arsitektur mini, bukan pretrained mmBERT maupun byte-exact PEFT interchange |
| RMDL LoRA | `include/rudy/ai/ai_lora_train.h`, `ai_rmdl_lora.h` dan implementasi C; export/import PEFT API | `rmdlTrainLora()` memakai jalur RMDL/GGUF dan SGD momentum—**tidak boleh diasumsikan kompatibel mmBERT**, optimizer/target/head mappings berbeda |
| Safetensors interop | `include/rudy/ai/ai_rmdl_to_safetensors.h`, `rmdlLoraImportPeft`, `rmdlLoraExportPeft` | Harus uji **impor checkpoint HF ModernBERT**, dimensi/axis/dtype, Q15-U, Q15-AA, dan roundtrip PEFT tanpa silent tensor omission |
| mmBERT model adapter | Tidak ditemukan modul `*mmbert*` atau `*modernbert*` di `src/ai` dan `include/rudy/ai` saat audit nama file | Perlu implementasi architecture-specific encoder, manifest, load path dan test, bukan hanya mapping nama |
| Model runtime lain | LFM3/BitNet native aktif, banyak perubahan dirty pada R8; plan inference E31–E38 sudah ada | **Isolasi** implementasi; jangan memodifikasi kernel inference LFM3 kecuali interface shared benar-benar perlu dan regresi ketat |

**Tidak terverifikasi:** apakah fitur autograd/LoRALinear yang terdokumentasi lulus semua operator dan CUDA parity pada snapshot HEAD ini. M0 akan menguji alih-alih menerima dokumentasi sebagai bukti.

## 2. Contract mmBERT-small dan Senopati Q15

### Model & bobot

- Model resmi `jhu-clsp/mmBERT-small`: **22 layer, hidden=384, 6 attention heads, intermediate=1152, vocab=256000, tokenizer Gemma 2, hingga 8192 token sesuai model config**.
- Q15 original v5 freeze: `G:\project\cika\apps\smartseller_senopati_rgs_rlcd\build\q15a-mmbert-headonly-reflex-guardian-v5\model.safetensors` SHA256 `cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6`; ONNX v5 SHA256 `0ae7c15253c5ac8c12aeb43fe5f64ddce3d3dba10fb72255502ecb69b`.
- Best previously compared **research** checkpoint Q15-U: SunGuard adapter 77,587 parameters, SHA256 `b3acc7921665b63cb3e2c1037c37ece4e5ebdbd81731bf16aebcd9b3e404588a`; **bukan** certified production model.
- Q15-AA architecture probe PyTorch+PEFT (baseline oracle only): final **4 layer [18,19,20,21]**, target 8 projections `attn.Wqkv` dan `attn.Wo`; **r=8, alpha=16, 73.728 parameter encoder LoRA**, GPU RTX 3070 Ti Laptop 8 GiB; forward/backward probe berhasil, **belum full LoRA training**. Log probe mencatat peak CUDA allocated ~584,582,656 bytes untuk *batch dua smoke*; **bukan** puncak end-to-end.
- Model Q15 memiliki **11 heads**: 5 Reflex + 3 Guardian + 3 SunGuard. Pada MVP, 8 head Reflex/Guardian harus **bitwise unchanged**. SunGuard U residual adapter boleh **frozen pada train stage pertama** agar efek LoRA encoder terisolasi; joint LoRA+SunGuard fine-tuning baru di milestone terpisah.
- Struktur `Wqkv`: 1152×384, `Wo`: 384×384. Parameter per layer LoRA rank-8: `8×(384+1152) + 8×(384+384) = 18.432`; empat layer **73.728** (harus dihitung ulang dari tensor nyata oleh test).
- Optimizer M1–M4: AdamW, deterministic seed, grad clipping, zero-init B, base encoder tetap frozen. Gunakan FP32 reference dulu; FP16/BF16 dan recompute belakangan dengan oracle parity.

### DATA tidak boleh salah sumber

- Untuk latihan awal: **Q15-X TRAIN 240** + **Q15-AA TRAIN 192** (36 keluarga; 432 AI Silver TRAIN), serta historical TRAIN only jika provenance/family leakage gate lulus. Hash Q15-AA TRAIN `d2620bc88d9f6228459703bf46991c4a79f38eb0d83498d190476d5849b2808e`, Q15-X source `b001887771d2f6fa0b41bcf7f3bf02dd12c979e67234ecad3f323a7356d9be00`.
- TRAIN, DEV, TEST harus terpisah berdasarkan *semantic/source family*, bukan acak per kalimat.
- Q15-R/S/T/U/X historical DEV/TEST **sudah dikonsumsi**; jangan melatih, tuning, memilih seed atau mempromosikan berdasarkan data itu.
- Semua contoh Q15-AA/X di atas **AI-authored + AI-self-labeled, BUKAN independent human gold**. Tidak boleh membuat skor produksi/akurasi riil atau memalsukan reviewer.
- Rudy membaca manifest hasil freeze dari Cika **read-only** dan menghasilkan output eksperimen terpisah; jangan mengubah file/DB Cika tanpa instruksi baru.

## 3. Dependency-ordered engineering milestones

| Milestone | Prioritas | Kerjakan | Artifact kunci | Gate |
|---|---|---|---|---|
| **RML-00** | P0 | Inventaris operator Rudy autograd, LoRALinear, safetensors, CUDA, CLI `rudy`; compile smoke existing tanpa menyentuh dirty CMake | `docs/audits/...-rml00-capability-ledger.md`, test matrix | Definisikan PASS/FAIL per operator; jangan klaim end-to-end dari doc |
| **RML-01** | P0 | Import tensor mmBERT safetensors, config, tokenizer fixture; semantik BF16/FP32, names/shapes, immutable checkpoint hash | `src/ai/native/mmbert_*.c` modul baru, fixture tensors | Tensor names/dtypes/shapes lengkap, no missing layer, no hash drift |
| **RML-02** | P0 | Full 22-layer mmBERT forward native: embedding, prenorm, packed Wqkv+Wo, RoPE, local/global attention, masking, GLU FFN, pooling + 11 heads | `include/rudy/ai/native/mmbert_*.h`, tests, layer trace | Per-layer hidden/logit parity against PyTorch frozen oracle; reject unsupported model variation |
| **RML-03** | P0 | Generic Rudy LoRA injection for **fused QKV** and Wo; 4 selected layers, r8 alpha16, exact freeze/isolation, forward/backward graphs | reusable `mmbert_lora` + gradcheck suite | 73.728 params; finite nonzero gradients; base exact SHA, frozen 8 heads |
| **RML-04** | P0 | Full native loss/backprop and AdamW on **real frozen 22-layer encoder + 4 LoRA layers**, clip/accumulate/restart/NaN checks, FP32 first | native TRAIN-only runner, adapters, optimizer state | Gradient parity against PEFT oracle; >=2 real optimizer steps, finite loss/grad, deterministic replay |
| **RML-05** | P1 | Training full 432 TRAIN corpus with model-specific 3 SunGuard heads; compare fixed model recipe to Q15-U; optional joint SunGuard adapter update as separate ablation | native Rudy LoRA checkpoint + hyperparam manifest | No consumed DEV/TEST; losses/grad/weights reproducible; no fake quality promotion |
| **RML-06** | P1 | PEFT `adapter_model.safetensors` + `adapter_config.json` export, import back to Rudy, merge/unmerge and inference parity | PEFT-compatible output and roundtrip tests | Target module exact; weights not transposed; max numerical error bounded; parent never overwritten |
| **RML-07** | P1 | GPU memory and throughput optimization: activation checkpoint, sequence packing, fused QKV, BF16/FP16 mixed precision + FP32 moments, CPU fallback test | benchmark machine profile, VRAM/latency/throughput | No regression vs FP32 gold oracle beyond precision budgets, no silent OOM or graph corruption |
| **RML-08** | P1 | Independent model benchmark on **new, consented human-reviewed unseen data**, error analysis by language/source, promotion criteria | frozen blinded benchmark + adjudication report | No neural/model promotion without external gold and accepted risk tradeoff |
| **RML-09** | P2 | Clean build Windows/Linux (CUDA optional), sanitizers and regression, release of Rudy training feature behind flag; rollback | release report, docs/examples, tests | Native-training feature flag only; previous LFM3, BitNet and Python compatibility suites unaffected |

**Critical path:** RML-00 → 01 → 02 → 03 → 04 → 05 → 06. RML-07 may start only after correct baseline (04/06); RML-08 runs **once on frozen, genuinely new human gold** and cannot be used for hyperparameter exploration. RML-09 requires applicable gates.

## 4. Numeric and experimental gate definitions

### Forward parity (M02)

1. Freeze model ID/revision, tokenizer assets, exact text, token IDs, mask, dtype, backend, and checksum. Compare **original frozen v5** not an unrelated self-initialized random encoder.
2. Trace embedding and every one of 22 layers: pre-norm, `Wqkv`, attention scores/masks, local/global attention output, FFN and residual; exact match shapes and finite values.
3. FP32 engineering target: **max absolute diff ≤1e-4**, **max relative diff ≤1e-3** where denominator is sufficiently large; reported tolerances are proposed acceptance thresholds, not observed results. Adjust only with documented numerical rationale **before** independent tests.
4. Sequences: 1, 16, 64, 96, 128, 256; batch 1/2/4; padding left/right if supported; role of windowed vs global attention explicit. For long contexts ≥512/8192 implement separately with resource gate.
5. Compare 11-head outputs, exactly **8 frozen Reflex/Guardian** head weights (not necessarily bitwise logits across different FP32 kernels). Never change v5 file.

### Backward / optimizer parity (M03–04)

- `Wqkv` LoRA `A[r,in]` and `B[out,r]`; `Wo` analogous. `ΔW = (alpha/r) × BA`. Zero-init B preserves initial original output; verify nonzero B gradient after backward, A gradient at initialization may legitimately be zero.
- Gradcheck central finite difference FP64/FP32 on 1-layer tiny tensors before testing 4-layer full graph. Compare selected A/B gradients and hidden input gradients to reference; initial proposed tolerance for FP32 gradients **max relative error ≤5e-3** on well-conditioned entries plus max absolute error ≤5e-4. These are gates, not claims.
- Validate known race/failure cases: grad accumulation, cancellation/restart, repeated forward/backward, mixed lengths, frozen-param zero gradients, NaN/Inf abort, optimizer state restore, checkpoint corruption, stale graph memory.
- Compare **one optimizer step** and **at least two sequential optimizer steps** from identical seed, weights, inputs and AdamW epsilon/weight-decay semantics. Hash originals before and after training; base and Q15-U remain unchanged.
- Validate loss implementation: source-weighted focal (including source trust), worst-family CVaR, cross-language alignment, KL rehearsal; compare each scalar and gradient separately, then full loss. Initial M04 can run standard CE for debugging, but M05 must cover target loss.

### Performance/memory (M07)

- Machine target: RTX 3070 Ti Laptop 8 GiB, and fallback CPU. Measure actual free VRAM, training peak `allocated/reserved`, pinned host RAM, swap, GPU utilization and warm throughput. Baseline isolated PyTorch+PEFT oracle under same data, batch, sequence, precision and seed.
- Initial explicit resource gate: **no OOM on batch=1, sequence=128, rank=8**, then target batch=2, sequence=256 and accumulation. Do **not** claim 585 MB end-to-end memory based on tiny smoke.
- Record median/p95 steps/sec and samples/sec across ≥20 warm steps (when valid), full epoch duration, peak VRAM/RAM, gradient-parity drift; no invented “faster than PEFT” claim. Early pilot can have fewer steps but is labelled provisional.
- Keep method and backend separate from inference LFM3 R8. Any regression of existing 232-suite native benchmark must be diagnosed before promotion.

## 5. Implementation / code placement (new, scoped)

Proposed files **only after M00 probes** (may evolve based on actual C ABI):

```text
include/rudy/ai/native/mmbert_model.h
include/rudy/ai/native/mmbert_lora_train.h
src/ai/native/mmbert_model.c
src/ai/native/mmbert_forward.c
src/ai/native/mmbert_lora_train.c
tests/test_suite_native_mmbert_forward.c
tests/test_suite_native_mmbert_lora_grad.c
tools/ai/mmbert_peft_oracle.py          # offline oracle ONLY
tools/ai/mmbert_checkpoint_contract.py # offline convert/validate
examples/mmbert_q15_lora_train.rdy     # native Rudy implementation
docs/audits/YYYY-MM-DD-rudy-rml*-*.md
```

Prefer reusing `include/rudy/ai/autograd.h`, `cuda_autograd.h`, and PEFT serialization components already present. New C/CUDA kernels only for a **measured missing semantic/operator**, not duplicating existing proven ones.

**No package-install or model download** implicitly; first check locally pinned model and licensing/version. Do not stage `build`, raw customer texts, DPAPI keys, tokenizer binaries or `*.safetensors` into Git.

## 6. Ready-to-execute task list: RML-00 → RML-01

- [ ] **00-A** Snapshot existing HEAD, tracked/dirty paths and worktree list. Never reset or reuse other agents' worktrees. Record OS/CPU/GPU, CUDA, compiler versions; available model files.
- [ ] **00-B** Build isolated **existing** LoRA/autograd CUDA smoke with opt-in build directory. Run direct tests and record current failures without patching unrelated inference.
- [ ] **00-C** Audit actual `nn.LoRALinear`/RMDL LoRA export/import, input strides/dtypes, CUDA resident tensor behavior, autograd embedding, layernorm, GELU, matmul, attention and RoPE backward.
- [ ] **00-D** Inventory mmBERT fused QKV, local/global attention and RoPE mapping vs actual loaded Q15 architecture; verify 22×384 and expected 73.728 LoRA params.
- [ ] **00-E** Write capability-gap ledger: existing/pass, exists/fails, missing, dependencies, minimal native extension. Capture first reliable numeric baseline.
- [ ] **01-A** Define versioned safe safetensors import contract with exact hashes; verify all 22 layers, 11 heads, and Q15-U adapter available without changing Cika.
- [ ] **01-B** Freeze fixed multilingual token fixture and intermediate tensor oracle outputs generated *offline* from original Q15-U; ensure no production secrets.
- [ ] **01-C** Implement smallest real Rudy native encoder forward slice (embedding + one ModernBERT layer). Expand to 22 only after direct layer-level parity passes.
- [ ] **01-D** Decide M03 initial adapter-only LoRA vs full last-four layer and document tradeoff. No “full LoRA training done” until backward from classification loss through real 22-layer graph.

## 7. Success / stop criteria

- **Technical MILESTONE-GO:** authentic mmBERT loaded; all 22 layers forward; LoRA last four layers backward; frozen weights protected; optimizer step + resume; PEFT roundtrip; no silent numeric or shape drift; reproducible tests on Rudy.
- **AI CANDIDATE-GO for further research:** on PREDECLARED TRAIN recipe, no risk-critical regression on separately created fresh development data, preserved benign quote and language groups. This is **not** production approval.
- **PRODUCTION MODEL-GO:** requires genuinely independent blind human gold, meaningful sample sizes, stratified per-risk/ID/EN/mixed performance, no unsafe ALLOW regression and actual deployment/integration gates **outside scope of this plan**.
- **STOP / rollback** on silent tensor omission/transposition, corrupted v5/checkpoint, nonfinite gradient, stale graph or GPU memory corruption, LoRA gradients missing, TEST leakage, impossible provenance, or significant regressions without a defensible explanation.

## 8. Avoid common mistakes

1. **Existing LoRA != pretrained mmBERT trainer.** Qwen mini example and RMDL custom reasoning loss do not establish equivalence.
2. **No head-only shortcut:** frozen hidden vectors can train only head, not encoder LoRA. Encoder LoRA requires backward through its dependent layers/activations.
3. **No fake PEFT compatibility:** checkpoint must load and reproduce numeric output in real PEFT reader, and roundtrip.
4. **No benchmark leakage:** Q15-U/W/X previously consumed tests and Q15-AA synthetic TRAIN are not human gold.
5. **Do not conflate Rudy runtime language with Python in example docs.** Native execution must be proved through actual `rudy` binary and C11/CUDA backend, not a `python` process.
6. **Do not update the current LFM3 R8-E31–E38 plan:** independent scopes and dirty modifications must not be interleaved.

## 9. Primary external references (architecture/oracle only)

- mmBERT-small official model config: https://huggingface.co/jhu-clsp/mmBERT-small
- mmBERT official repo: https://github.com/jhu-clsp/mmBERT
- PEFT LoRA reference: https://huggingface.co/docs/peft/main/package_reference/lora
- Rudy local: `docs/autograd.md`, `docs/nn.md`, `include/rudy/ai/ai_rmdl_lora.h`, `include/rudy/ai/ai_lora_train.h`, `include/rudy/ai/cuda_autograd.h`, `tests/test_suite_cuda_neural_autograd.c`, `tests/test_suite_rmdl_lora_q3.c`.

**Plan end state as of 2026-11-03: code capability discovery and plan drafted; *native mmBERT real training not yet implemented or certified*.**
