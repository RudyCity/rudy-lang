# Rudy Lang — Native mmBERT End-to-End Training Completion Plan
## Tokenizer Native · Encoder 22 Layer · Fused SDPA Backward · GPU 8 GiB

**Tanggal:** 2026-11-03  
**Workspace:** `G:\project\rudy-lang`  
**Branch:** `master` — *tidak membuat worktree baru*  
**Status:** **ACTIVE PLAN / IMPLEMENTATION NOT COMPLETE / PRODUCTION NO-GO**  
**Dokumen induk:** [Native mmBERT-small LoRA Training Master Plan](2026-11-03-rudy-native-mmbert-small-lora-training-master-plan.md)  
**Audit baseline:** [RML09 432-step, tokenizer, CUDA & gold audit](../audits/2026-11-03-rudy-rml09-q15-432-tokenizer-cuda-gold-scorecard-independent-audit.md)  
**Commit baseline pekerjaan tervalidasi:** `b17fee396a03e23b9832c927395c390fa85132fb`

> **Tujuan utama:** memindahkan jalur training mmBERT-small dari *hybrid frozen-prefix* menjadi pipeline **Rudy native** yang membaca input, melakukan tokenisasi, memuat checkpoint, menjalankan forward 22 layer dan backward LoRA, menghitung attention SDPA yang terdiferensiasi, serta mengukur penggunaan CUDA pada GPU 8 GiB secara dapat diaudit. Python/Transformers dipakai **hanya untuk oracle dan fixture independen**, bukan menjalankan inferensi/training pada jalur produksi Rudy.
>
> **Batas pekerjaan:** ini adalah pengembangan **runtime Rudy Lang** generik untuk ModernBERT/mmBERT; Senopati Q15 dipakai sebagai workload uji riil. Tidak melakukan pengembangan Smart Seller, tidak menyentuh checkpoint Q15 induk, tidak mengklaim human-gold tersedia, dan tidak mempromosikan model.

---

## A. Fakta baseline — mana yang sudah terbukti dan mana yang belum

| Area | Bukti yang sudah ada | Gap yang harus ditutup |
|---|---|---|
| Checkpoint mmBERT | Pretrained Q15 v5 hash-pinned; 22 layer, 384 hidden, 6 attention heads, intermediate 1152; 11 classifier heads | Loader native terpadu berbasis manifest + validasi semua tensor, bukan fixture layer yang diekstrak Python |
| Tokenisasi | `tokenizer.json` asli 34.363.441 byte, SHA256 `1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a`; Rust official oracle **432/432** token sequences cocok | Engine Rudy native yang menerapkan **BPE + Metaspace U+2581 + Replace(space → ▁) + byte fallback + special token template** |
| Forward encoder | Native Rudy 22 layer/11 heads parity pada 1, 2, 8 token; padding 8; local/global SDPA teruji pada panjang 129 | Eksekusi 22 layer dalam **satu API dinamis** dari token ID, termasuk embedding, mask, RoPE dan klasifikasi pada panjang berubah |
| Training LoRA | **432 TRAIN** AI Silver, 36 keluarga, 12 segmen × 36 AdamW steps; LoRA r8/alpha16 pada Wqkv+Wo di layer 18–21, **73.728 parameter** | Prefix encoder 0–17 **masih dihitung PyTorch offline**, head/loss/optimizer belum berada pada pipeline raw text Rudy end-to-end |
| Optimizer & interop | Checkpoint F64 optimizer/resume; F32 PEFT 16 tensor exact; final adapter SHA256 `8edef0e01c5f125513bf1c544789ecd57cf7dd3da13d10423191022c01051835` | Atomic multi-step resume, crash/OOM recovery, optimizer state saat batch dinamis, integrasi loader native |
| Attention gradient | Differentiable `matmul → softmax → matmul`, real Q15 Q/K CUDA gradient parity; CUDA F64 row-softmax forward/backward teruji | **Fused `scaled_dot_product_attention` backward** untuk Q/K/V, mask, 2D/3D/4D, lokal/global, CPU dan CUDA |
| GPU 8 GiB | RTX 3070 Ti Laptop 8 GiB; isolated 36-step replay, CUDA softmax output verified; allocator sample `794,357,104` byte | Angka itu **bukan peak VRAM proses**. Perlu profiling proses, kernel timeline, mixed precision, OOM-safe batching & konteks panjang |
| Uji & release | 432/432 oracle, 42 integration tests, 7 targeted native suites lulus | Full 232-suite belum selesai pada satu proses BitNet panjang; clean build + Linux optional + performance regression belum certified |
| Independent evaluation | Validator signed human-gold & scorecard tersedia | Real external signed packet masih **0 case / 0 review**; **tidak dibahas sebagai pekerjaan yang bisa otomatis diselesaikan oleh AI** |

**Kontrak tetap:** sumber Q15 v5 SHA256 `cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6`. Semua perubahan harus menjaga hash tersebut dan tidak menggunakan DEV/TEST lama sebagai TRAIN.

---

## B. Arsitektur tujuan

```text
Input text / batch samples
    ↓
Rudy Native Gemma/Metaspace BPE tokenizer (exact HF tokenizer.json)
    ↓ input_ids, attention_mask, lengths, source provenance
Rudy Native mmBERT Model Loader
    ├── pinned config + immutable safetensors
    ├── embeddings / pos config / all 22-layer weights
    └── classifier heads + PEFT LoRA adapters
    ↓
Rudy mmBERT Encoder (all 22 layers)
    ├── embedding + normalization
    ├── RoPE local/global
    ├── fused/batched QKV → SDPA with masking
    ├── gated MLP, residuals and final norm
    └── activation checkpoint/recompute as needed
    ↓
Training heads (initially SunGuard; optional other heads behind config)
    ↓ classification loss + safety-aware metrics
Rudy Autograd
    └── SDPA backward + LoRA Wqkv/Wo + LayerNorm/MLP gradient
    ↓
Rudy AdamW + scaler/clip + scheduler + per-step resumable state
    ↓
Atomic F64 training checkpoint + F32/BF16 PEFT adapter export
    ↓
Independent PyTorch oracle, native regression and GPU profiler
```

**API yang perlu disediakan** (detail internal dapat berkembang, tetapi harus dapat diuji):
- `mmbert.load(model_manifest, adapter?, backend="cpu|cuda")` — validasi tensor, dtype, config, hash.
- `mmbert.tokenize(texts, truncation, padding, max_length)` — exact official semantics, deterministik.
- `mmbert.forward(input_ids, attention_mask, return_hidden?)` — tidak terikat fixture 1/2/8 token.
- `mmbert.train_step(batch, head_labels, optimizer, config)` — backprop native, no Python fallback.
- `mmbert.save_training_state_atomic(path)` dan `mmbert.resume(path)` — adapter, optimizer state, global step, RNG, provenance/checksum.
- `rudy ai benchmark mmbert --backend cuda --profile-memory --profile-kernels` — hasil JSON yang jelas sumber metriknya.

API tidak boleh hard-code nama Senopati ke C core. Aplikasi memetakan 11 heads sebagai metadata dan konfigurasi model.

---

## C. Urutan kerja dan dependensi

```text
M0: Lock baseline, guard dirty files, oracle & clean isolated build
        ├──────────────┐
        ↓              ↓
M1: Native tokenizer   M2: SDPA backward CPU+CUDA
        └───────┬──────┘
                ↓
M3: Integrate loader + embeddings + full 22-layer forward
                ↓
M4: Native last-4 LoRA end-to-end training from text, then full-graph grad
                ↓
M5: GPU 8 GiB memory/throughput optimization + resume/OOM
                ↓
M6: Independent regression/packaging/feature-flag release gate
```

M1 dan M2 dapat dikembangkan paralel **di file berbeda**, tetapi penggabungan harus dijalankan berurutan setelah masing-masing memenuhi parity. M3 dimulai dari CPU reference untuk memisahkan masalah arsitektur dari CUDA. M5 **tidak** mengoptimasi hasil salah — parity M2/M4 merupakan blocker sebelum performance claims.

---

## D. Milestone implementasi

### M0 — Snapshot, kontrak, dan build yang terisolasi [P0]

**Tugas**
- [ ] RML10-00: audit `git status` dan inventaris file C/CUDA yang sedang dimodifikasi agen lain. **Jangan reset, stash, checkout, stage atau overwrite milik agen lain**.
- [ ] RML10-01: buat build output baru di `build/rml10-mmbert/` dari **sumber saat ini yang diaudit**, tidak membuat worktree. Simpan commit HEAD, manifest hash file sumber, compiler, CUDA toolkit dan build flags.
- [ ] RML10-02: siapkan immutable oracle set untuk panjang **1, 2, 8, 17, 43, 64, 128, 129, 256, 512**, dan smoke 8192 dengan anggaran memori. Berisi semua layer trace, RoPE, Q/K/V, masks, logits serta gradien; letakkan di ignored `build/`.
- [ ] RML10-03: buat command terisolasi untuk menjalankan tujuh suite native relevan dan semua test RML lama; catat status full 232-suite sebagai **belum selesai**, hindari klaim PASS.
- [ ] RML10-04: seluruh gate menolak perubahan checksum original checkpoint/tokenizer, tensor NaN/Inf, bad shape, dan konsumsi TEST selama training.

**Exit criteria M0:** manifest model dan tokenizer valid, fixture hash-sealed, baseline 7 native suite + 42 integrasi repeat PASS, build isolated tanpa memodifikasi binary default Rudy.

### M1 — Tokenizer mmBERT native yang ekuivalen penuh [P0]

**Implementasi:** modul generik `include/rudy/ai/native/tokenizer_metaspace_bpe.h`, `src/ai/native/tokenizer_metaspace_bpe.c`, terintegrasi dengan `torch.tokenizer`/AI tokenizer Rudy melalui mode model-specific; penamaan final mengikuti codebase.

**Tugas**
- [ ] RML10-10: parse tokenizer.json asli dengan batas memori, ukuran file, schema/type dan hash. Reject unsupported pretokenizer/normalizer, ambiguous merge entries, special token collisions dan pathological tokenizer inputs; tidak silently memakai GPT-2 BPE.
- [ ] RML10-11: support Unicode UTF-8, Metaspace `▁`, normalizer `Replace(" ", "▁")`, split, byte fallback, 256K vocab/rank merges, unknown handling dan added/special token semantics.
- [ ] RML10-12: implement rank-based BPE merge dengan struktur indexed/hash-map yang efisien; hasil harus deterministik dengan whitespace berulang, newline, emoji, combining mark, CJK dan mixed ID/EN.
- [ ] RML10-13: BOS=2, EOS=1, PAD=0, attention mask, truncation policy, padding left/right yang dipilih eksplisit, single/pair sequence sesuai postprocessor resmi; exact `encode/decode` kontrak.
- [ ] RML10-14: batch tokenizer multi-input, error handling invalid UTF-8/oversized text, leak/overflow guard dan streaming tokenization opsional **setelah exactness terpenuhi**.
- [ ] RML10-15: test differential di Rudy terhadap HF Rust tokenizer pada **432/432 TRAIN ID exact** (bukan hanya panjang), plus **≥200 contoh baru** bahasa ID, EN, code-mix, emoji, CJK, byte fallback dan whitespace yang tidak diambil dari DEV/TEST Q15.
- [ ] RML10-16: memory benchmark tokenizer startup/cache/throughput; cache immutable tokenizer dengan tenant/request isolation bila kelak dipakai aplikasi, tetapi tidak memasukkan logika tenancy ke runtime core.

**Exit criteria M1:** **0 mismatch token ID** untuk 432 TRAIN + ≥200 fresh differential strings; test BOS/EOS/padding/truncation/Unicode roundtrip dan negative path lulus; tidak ada Python/Transformers pada runtime Rudy.

**Catatan:** existing `src/ai/ai_bpe.c` dapat direuse setelah audit semantik, bukan diasumsikan kompatibel; tokenizer resmi memiliki `tokenizer.json` **34 MB** dengan schema Gemma/Metaspace, sehingga parser generik Qwen saja tidak memadai.

### M2 — Fused SDPA forward + backward lengkap [P0]

**Implementasi:** perluas `src/ai/torch_ops.c`, `src/ai/autograd_ops.c`, `src/ai/autograd_engine.c` serta CUDA backend opt-in tanpa merusak `torch.softmax` yang sekarang sudah diuji.

**Tugas**
- [ ] RML11-20: definisikan ABI `SDPA(q,k,v, attn_mask?, causal?, dropout_p?, scale?, local_window?)`, shape 2D/3D/4D; head grouping/QKV split, broadcast, mask semantics dan supported dtypes. Fail closed untuk kombinasi tak didukung.
- [ ] RML11-21: buat CPU reference dengan stable log-sum-exp softmax. Pastikan finite output untuk masked rows yang sah; definisikan perilaku *fully masked rows* secara eksplisit.
- [ ] RML11-22: implement backward analitik yang terdiferensiasi:
  - `P = softmax((QKᵀ) * scale + mask)`; `O = PV`
  - `dV = Pᵀ dO`, `dP = dO Vᵀ`
  - `dS = P ⊙ (dP - row_sum(dP ⊙ P))`
  - `dQ = scale * dS K`, `dK = scale * dSᵀ Q`
  - Mask *additive* bukan parameter trainable kecuali secara eksplisit diset demikian; verify correct broadcast-accumulation.
- [ ] RML11-23: gradient accumulation ketika Q/K/V dibagi ke beberapa graph node atau LoRA; no missing `requires_grad`, accidental detach, overwritten shared gradient, atau propagation lewat padding.
- [ ] RML11-24: optimasi tiled/fused CUDA forward dan backward (FP32 first, F64 oracle; kemudian BF16) dengan one-pass log-sum-exp/blockwise softmax. Tidak wajib menulis matrix `seq×seq` penuh untuk long context.
- [ ] RML11-25: include bias/mask/local/global (window=128; radius 64 pada Q15), RoPE backward dan ragged padding untuk 1,2,8,64,128,129,256,512 serta **long-context smoke**.
- [ ] RML11-26: **finite-difference + independent PyTorch gradcheck** untuk seluruh Q/K/V, bukan hanya LoRA-B head0. Tolak kernel yang benar pada forward tetapi salah pada backward.
- [ ] RML11-27: negative-control mask removal/transpose mismatch, zero-length, invalid dims, NaN/Inf, cancellation/OOM dan deterministic replay.
- [ ] RML11-28: pastikan `torch.nn.functional.scaled_dot_product_attention` yang dipanggil dari **native Rudy graph** benar-benar memasang backward node, bukan wrapper forward-only; jalur CPU tetap memiliki fallback eksplisit dengan tracer, tidak silent cuda→cpu.

**Exit criteria M2:** Q/K/V backward parity pada CPU & CUDA dengan toleransi **FP32 forward max-abs ≤1e-4, gradient rel-L2 ≤1e-3**, tighter F64 oracle **≤1e-8** jika akumulasi valid; exact masking/row semantics; kernel output GPU-resident pada jalur GPU; fallback event tercatat; no lost gradients. Ukuran tolerance harus disesuaikan dengan dtype/shape dan **dikunci sebelum benchmark**.

### M3 — Loader dan full 22-layer forward native dari token ID [P0]

**Tugas**
- [ ] RML12-30: buat manifest native mmBERT: model config, tokenizer schema, 22 layer, hidden=384, 6 heads, intermediate=1152, dtype, local/global config, RoPE theta, final norm dan 11 heads.
- [ ] RML12-31: loader safetensors mapping otomatis, shape/type checks, tensor optional whitelist, immutable source hash; read-only mmap/lazy load sesuai API Rudy. Jangan menulis ke checkpoint pretrained.
- [ ] RML12-32: native embeddings/token gather dari token IDs; norm/residual; 22 loop layer generik: pre-norm, packed Wqkv, RoPE, 6-head SDPA, Wo, GLU FFN dan final norm.
- [ ] RML12-33: support attention mask dinamis dan local/global layer-specific; test **full 129 token** agar windowed attention benar-benar teruji dalam encoder, bukan hanya operator.
- [ ] RML12-34: support pooling dan semua 11 heads untuk **inference**, dengan head schema dinamis; jangan hard-code logika Senopati di runtime.
- [ ] RML12-35: batch ragged/padded dengan `B×L` dan `B×heads×L×d`, validate mask/position ID/length, guard B=0, L=0, L>config limit.
- [ ] RML12-36: differential oracle output per-layer + logits pada 1,2,8,17,43,129,256,512 token. Dalam model/precision sama, target final-logit FP32 max-abs ≤1e-3; gunakan layer-by-layer error budget untuk mendeteksi drift kumulatif.
- [ ] RML12-37: freeze mode layer 0–17 tanpa preprocessing PyTorch dan trainable mode layer 18–21. Pastikan gradien ke layer 0–17 dimatikan/stop-grad hanya sesuai konfigurasi, **bukan karena activations berasal dari Python**.

**Exit criteria M3:** panggilan Rudy dari **token ID langsung** menghasilkan logits 22 layer + 11 heads yang cocok dengan PyTorch di panjang dinamis; seluruh tensor prefix dihitung **di Rudy**. Error ketika mask/shape/model type tak cocok. Python tidak dipakai dalam produksi forward.

### M4 — Full native training pipeline dari text hingga LoRA [P0]

**Tugas**
- [ ] RML12-40: sambungkan M1+M3+M2: `text → token IDs → 22-layer forward → task heads → loss → autograd → LoRA gradient → AdamW`.
- [ ] RML12-41: implement dataset stream training dengan provenance lock, shuffled family-aware sampler dan mini/microbatch; **432 TRAIN only**, jangan menyentuh DEV/TEST lama.
- [ ] RML12-42: latih 3 head SunGuard (verdict, threat, severity), dengan loss weighting, risk-aware false-ALLOW penalty dan teacher-consistency sebagai **ablation terpisah**; head lain frozen. Bandingkan dengan baseline one-head training tanpa memutus backward.
- [ ] RML12-43: LoRA trainable `layers18..21.attn.Wqkv/Wo`, r8 alpha16, 73.728 params. Pertahankan parent checkpoint/hash dan 8 frozen heads; no hidden base-weight updates.
- [ ] RML12-44: state resume *atomic*: 16 LoRA tensors, AdamW moments, global step, RNG, shuffle position, dataset hashes, learning rate, gradient scaler, precision/memory settings; crash mid-step tidak boleh menerbitkan checkpoint parsial.
- [ ] RML12-45: deterministic interrupted-vs-uninterrupted *equivalence* pada sejumlah langkah dan one full 432-row pass; compare final 16 PEFT tensor hashes jika sama backend/precision/seed.
- [ ] RML12-46: CUDA/CPU parity dan independent PyTorch/PEFT parity pada beberapa **real Q15 TRAIN-only** samples/gradients; data TEST tidak dipakai untuk tuning.
- [ ] RML12-47: benchmark native end-to-end **432 samples** dengan clear versions: base 4-layer frozen-prefix vs full-native prefix, same batch/seed/hardware; laporkan quality metrics TRAIN only, bukan quality generalization.

**Exit criteria M4:** 432/432 baris benar-benar mengalir dari **text/tokenizer Rudy hingga optimizer Rudy** tanpa PyTorch di runtime; hasil checkpoint dapat di-resume dan dimuat PEFT; gradien LoRA diverifikasi; operator CUDA tak silent fallback. **Belum menjamin kualifikasi model Q15 tanpa human gold independen.**

### M5 — GPU 8 GiB: profiling, memori dan ketahanan [P1, setelah parity]

**Tugas**
- [ ] RML13-50: definisikan profil hardware (GPU RTX 3070 Ti Laptop 8 GiB), driver/CUDA, clocks, thermal/power, CPU/RAM, precision, batch, model SHA, sample lengths, native binary SHA.
- [ ] RML13-51: instrument **per-process** allocation/peak via CUDA allocator stats dan `cudaMemGetInfo` baseline+peak delta; tampilkan keterbatasan WDDM/nvidia-smi. Jangan menyebut *whole-GPU used* sebagai VRAM Rudy.
- [ ] RML13-52: profiler kernel timeline/transfer host↔device, per-op allocations dan synchronizations. Tandai setiap `cuda→cpu→cuda` dan pastikan SDPA, LayerNorm, matmul, RoPE dan optimizer paths yang diklaim GPU benar-benar resident.
- [ ] RML13-53: buat reproducible benchmark matrix:
  - lengths **16, 32, 64, 128, 129, 256, 512, 1024, 2048**, lalu opsi 8192;
  - microbatch **1,2,4,8** bila muat; gradient accumulation untuk effective batch;
  - CPU FP32, CUDA FP32, CUDA BF16+FP32 master/moments; compare same work;
  - warmup terpisah, ≥5 measured runs per stable configuration; median/p95 step-ms, tokens/s, peak VRAM, host RAM, compile/warmup, error delta.
- [ ] RML13-54: optimasi bertahap: packed QKV GEMM, reuse workspace, fused SDPA, activation checkpoint/recompute, efficient RoPE cache, optimizer states FP32, short-seq bucketing/packing dengan mask terjaga.
- [ ] RML13-55: **OOM fail-closed**: preflight capacity, bounded allocator, optional dynamic microbatch reduce/retry, rollback optimizer+RNG to pre-step, no partially saved checkpoint, service/session reusable.
- [ ] RML13-56: stress context long: 1024/2048/8192 dengan blockwise attention dan memory limit; **jika 8192 batch tertentu tidak muat dalam 8 GiB, catat UNSUPPORTED/CONFIGURATION NO-GO**, bukan crash atau klaim palsu.
- [ ] RML13-57: fault injection: CUDA unavailable, DLL symbol missing, allocation fail, NaN gradients, cancellation, repeated resume, driver reset; CPU fallback harus sesuai configured policy dan dapat dilacak.
- [ ] RML13-58: benchmark comparison immutable vs old mixed GPU/CPU result: bukan sekadar waktu startup, harus identik workload/precision, input/label/seed; speedup dihitung dari interval confidence/median, jangan overclaim 1 trial.

**Exit criteria M5:** profil **process-attributed peak VRAM** dan kernel timeline lengkap; tidak ada silent fallback; repeatable throughput; full training minimal 432 real TRAIN steps dalam konfigurasi yang dinyatakan **≤8 GiB measured process peak** dengan headroom yang ditentukan, finiteness dan resume. Tidak wajib mendukung 8192 dengan batch>1 pada 8 GiB jika tak feasible; batas terdokumentasi jelas.

### M6 — Integrasi, CI dan release gate [P1/P2]

**Tugas**
- [ ] RML14-60: regresi native CPU/CUDA 1/2/8/17/43/64/128/129/256/512, semua 11 heads, 3 training heads, 432 token ID exact dan gradient parity.
- [ ] RML14-61: regresi Python/Rudy **232 suite** secara suite-isolated/subset agar satu BitNet hang tidak menggantung seluruh audit; timeout per suite, catat PASS/FAIL/TIMEOUT dengan log terpisah. Uji LFM3 dan BitNet compatibility tetap wajib.
- [ ] RML14-62: clean/reproducible Windows Release build dan Linux CPU build; CUDA optional di Linux jika toolchain tersedia; CMake/ABI version guard untuk build tanpa CUDA.
- [ ] RML14-63: UBSan/ASan sesuai toolchain, fuzz tokenizer adversarial/untrusted tokenizer.json, invalid safetensors, mask shape, zero-sized and huge allocations.
- [ ] RML14-64: CLI/docs runnable example untuk full native tokenizer/train/infer/adapters; jangan ship model/dataset user ke Git.
- [ ] RML14-65: feature flag `experimental_mmbert_native_training` default **OFF**, telemetry error/performance tanpa menyimpan raw PII, rollback ke pinned previous runtime on failed gate.
- [ ] RML14-66: independent re-audit: audit hash, exact model/tokenizer, all tests, CPU/CUDA numerical parity, receipt completeness, no training/test leakage, no unsupported GPU claims.
- [ ] RML14-67: pisahkan status **Rudy technical runtime GO** dari **Q15 model production GO**; produksi model tetap **NO-GO** sampai real human-gold evaluation dan legal/provenance review.

**Exit criteria M6:** clean builds, applicable tests semua lulus, full 232 suite dengan timeout provenance, ABI stable, docs and isolated example work, new release gate signed/sealed by independent reviewer, rollback tested. *Rudy technical release* dapat dinilai terpisah dari *Senopati safety model production*.

---

## E. Acceptance test matrix (wajib sebelum milestone GO)

| Kontrak | Input / test | Wajib |
|---|---|---|
| Tokenizer exact IDs | 432 original TRAIN + ≥200 fresh challenge strings | 0 mismatch; BOS/EOS/padding/Unicode/byte fallback tested |
| Native full encoder | 22 layers + 11 heads, lengths 1/2/8/17/43/129/256/512 | independent hidden/logit parity; no Python run in native graph |
| Local vs global window | 128 boundary, 129+, masked padding | masks affect output; correct grad; negative controls fail |
| SDPA grad CPU | Q/K/V gradients vs PyTorch, shape 2D/3D/4D | agreed precision error budget, finite all gradients |
| SDPA grad CUDA | F64 oracle + FP32/BF16, padded/local/global | GPU-resident, numeric parity, no silent fallback |
| LoRA full-pipeline | 432 AI Silver TRAIN, r8 α16, 4 last layers | 432 verified native steps, 73.728 LoRA params, immutable parent |
| Checkpoint/replay | interrupt at sampled steps; reload full state | equal losses/weights to uninterrupted run in same backend |
| PEFT interop | export and import all 16 tensors | all exact F32 keys and active modules, no transpose drift |
| GPU memory | matched workload/precision, ≥5 stable iterations | peak process VRAM <8 GiB for advertised config, no OOM/stale state |
| Long sequence | 1024, 2048 and bounded 8192 probe | no silent quadratic OOM, bounded failure or verified support |
| Cross-feature Rudy | Python compatibility, 232 registered suites, LFM3/BitNet | structured PASS/FAIL/TIMEOUT; no new regressions |
| Safety/model quality | NEW independent real human gold | **out of scope for automatic completion**; do not claim quality/promote |

**Numerical reporting rule:** setiap tabel hasil harus menyertakan dtype, device, model hash, input seed/length, backend, max-abs error, rel-L2 grad error, test status, dan artifact SHA. No replacing measured values with assumed ones.

---

## F. Risk register dan mitigasi

| Risiko | Tingkat | Mitigasi |
|---|---|---|
| Generic BPE tidak ekuivalen dengan Gemma Metaspace | P0 | Load schema resmi; fail closed; 432+200 exact-ID differential suite |
| Rantai gradient terputus dalam fused SDPA | P0 | Numerical Q/K/V gradcheck, graph recording inspection, negative tests |
| Salah pada broadcast local/global mask | P0 | 128/129 boundary + padding cases; test mask ablation |
| 22-layer full training terlalu berat untuk 8 GiB | P0 | Frozen prefix first; incremental activation checkpoint; BF16/microbatch/accumulation, explicit capacity gate |
| CPU fallback tersembunyi | P0 | Kernel profiler, device asserts setiap intermediate kritis, strict no-fallback mode |
| Segmen training restart tidak deterministik | P0 | Atomic F64 state, RNG/shuffle position, interrupted-vs-uninterrupted parity |
| Repo sedang dimodifikasi agen lain | P0 | Scoped files+staging, isolated `build/`, no worktree, preserve dirty file changes; coordinate C/CUDA edits |
| Full Rudy regression hang di BitNet | P1 | suite timeouts, process ownership checks, preserve log, no invented global PASS |
| Dataset AI Silver tampak seperti human gold | P0 | provenance lock dan **training-quality vs independent-quality** gate terpisah |
| Leaking model/tokenizer files into Git | P1 | ignore `build/` and assets; commit only code, tests, docs, no checkpoint/credential |

---

## G. Definisi selesai & instruksi eksekusi untuk agent/engineer

### Definition of Done — Rudy native training

1. **Tidak ada Python/HF dalam jalur training runtime**, dari teks ke gradients/update: tokenizer+encoder+SDPA+LoRA+optimizer semua dieksekusi Rudy.
2. **22/22 encoder layer** dijalankan dari input token Rudy; LoRA update 18–21 dan semua frozen invariants valid.
3. Forward dan backward SDP attention benar pada CPU/CUDA, including local/global, padding, ragged batches dan nontrivial sequence.
4. 432 TRAIN rows diproses dalam **pipeline native end-to-end**, bukan bank aktivasi Python; interrupted/restart deterministic, PEFT exact mapping.
5. GPU 8 GiB memiliki **per-process peak VRAM** dan throughput measured untuk konfigurasi terpublikasi; OOM rollback dan fallback behavior diuji.
6. Full applicable regression/cross-platform build and immutable audit tersedia, tanpa mengganggu runtime LFM3/BitNet.
7. Rudy feature dapat dinyalakan hanya setelah technical gate; **Senopati Q15 production tetap NO-GO tanpa gold manusia dan risk eval**.

### Working instructions

- Fokus pada repo **Rudy Lang** di `G:\project\rudy-lang`; Cika hanya sebagai **read-only fixture dan oracle**.
- Gunakan branch `master` yang ada. **JANGAN membuat worktree baru**, menghapus dirty files milik agen lain, atau menimpa binary eksperimen.
- Tahap pertama tiap sesi: `git status --short`, verifikasi source checkpoint, tokenizer, hash receipts; pilih target milestone belum selesai.
- Simpan development scripts, tests, dan audit; commit **hanya file scoped** setiap milestone setelah uji. Push **hanya** bila diminta.
- Gunakan dua release gates: **technical Rudy runtime** dan **model Senopati Q15**. Fail-closed dan jujur tentang incomplete/NO-GO.

**Prioritas berikutnya yang paling layak mulai:** **M0 → M1 tokenizer Metaspace BPE** dan **M2 fused SDPA backward**. Integrasikan 22 layer (M3–M4) hanya setelah kedua kontrak benar; GPU 8 GiB dioptimasi dari baseline numerik yang sudah dibekukan.

---

## RML22 update — CUDA deterministik, Linux GPU, dan instalasi global (2026-11-03)

**Status:** Rudy runtime production **NO-GO**; Senopati Q15 model **NO-GO**. Tambahan ini memperbarui status pencapaian di atas tanpa mengubah catatan historis milestone.

| Gate | Bukti terverifikasi | Status |
|---|---|---|
| Rust native LoRA Windows / Linux | 12/12 unit tests pada masing-masing OS | PASS |
| CUDA FP32 operator, 17/129 token | Windows 3/3 dan GPU WSL Ubuntu 3/3 | PASS |
| CUDA FP32 operator 256/512 token, local/global | GPU WSL nyata 4/4; NumPy independent | PASS operator-only |
| Backward CUDA deterministik | Dua kernel, tanpa `atomicAdd` K/V; 12 training kontinu vs 1+11 resume SHA **identik** | PASS 12-step |
| Full encoder mmBERT 22-layer final-hidden parity 256 dan 512 | Threshold tetap `0.001`, kandidat frozen + unseen belum lulus | **FAIL** |
| GPU-resident full graph, peak VRAM proses dan real driver OOM | SDPA masih hybrid CPU/GPU | **NOT CERTIFIED** |
| 432-step replay dan clean-current-source 232/232 | Belum diuji lengkap pada source saat ini | **NOT CERTIFIED** |
| Human-gold independen + safety review Q15 | Belum ada review manusia eksternal yang sah | **NO-GO** |

Checkpoint 12-step kontinu dan 1+11 resume menghasilkan SHA-256 `2c56d57eeec55b159b49c802e010c52e29b80461394e22fd9ef4c9405613360f`, loss delta 0, TRAIN-only, 73.728 LoRA trainable parameters. Ini membuktikan replay yang diuji, **bukan** seluruh 432-step atau portabilitas semua GPU.

### Instalasi CLI Windows secara global (scope user)

Rudy C CLI dari build Release terisolasi saat workspace masih **dirty** telah dipasang ke user PATH: `%LOCALAPPDATA%\Programs\rudy\rudy.exe`, `%USERPROFILE%\bin\rudy.exe`, `%USERPROFILE%\.local\bin\rudy.exe`. Versi `Rudy 7.256.1 (Windows x64)` dan SHA-256 `983a776d4edb0882710608b30bfb7808ef74407945ce74c4e5a6a61c8c1b58d2` terverifikasi pada tiga salinan. `rudy --version` PASS dari direktori TEMP di luar repo.

Binary ini **developer install**, bukan clean-source production release; user-global bukan machine-global, tidak memasang Rust LoRA trainer atau backend CUDA Linux ke dalam Rudy C CLI. Binary sebelumnya dicadangkan di ignored `build/rml22-global-install/backups`, bukti detail di ignored `build/rml22-global-install/global-install-verified.json`.

### Prioritas yang masih wajib

1. Perbaiki full-encoder strict 256 dan 512 token pada frozen dan unseen inputs tanpa pelonggaran threshold.
2. Real OOM recovery, GPU-resident optimizer/encoder, whole-process VRAM peak, dan 8 GiB admission.
3. 432-step deterministic GPU replay, snapshot clean, exact binary Windows/Linux regression 232-suite.
4. Human-gold Q15 asli, blind reviewer manusia independen, provenance, lisensi, safety metric, manual approval.

**Audit:** `docs/audits/2026-11-03-rudy-rml22-deterministic-cuda-real-linux-training-replay.md`. **Instalasi:** `docs/audits/2026-11-03-rudy-rml22-global-user-cli-install-verification.md`.
