# Rudy Lang — R8-E31–E38 Native Inference Optimization & Production Readiness Master Plan

> **Tanggal:** 2026-11-03 (Asia/Jakarta)  
> **Workspace:** `G:\project\rudy-lang`  
> **Branch aktual saat checkpoint:** `master`, HEAD teramati `c1bf01907da5` pada 2026-11-03; working tree memiliki perubahan concurrent/untracked sehingga wajib diverifikasi ulang pada setiap release/build claim  
> **Status dokumen:** ACTIVE IMPLEMENTATION CHECKPOINT — E31 local cert dan E33-E/E35 synthetic quality sudah memiliki bukti scoped PASS; E33-F distribution masih FAIL, E34 target-host BLOCKED, keseluruhan production **NO-GO**  
> **Pemilik runtime:** Rudy Lang native inference engine; target awal LFM3-1.7B dengan GGUF Q4_K_M/Q6_K/Q8_0; kompatibilitas BitNet tetap dilindungi  
> **Rujukan induk:** `docs/plans/2026-11-02-rudy-lfm3-native-loading-memory-throughput-optimization-master-plan.md`

## 0. Executive decision

**Prioritas pertama adalah R8-E31 (prefill CPU) dan R8-E32 (timeout), kemudian R8-E33/E35 (kualitas), R8-E34 (bukti host Instabox), R8-E36/E37 (memori dan multi-session), lalu R8-E38 (release candidate).** Eksperimen berbeda boleh dijalankan paralel hanya jika tidak memakai model/source/host yang bertabrakan dan tidak mengganggu pengukuran performa.

Pengembangan harus berpusat pada **Rudy sebagai inference runtime**. Dilarang mengganti runtime produksi dengan Ollama, llama.cpp, vLLM, atau Python/Transformers. PyTorch/Transformers **boleh** digunakan **offline sebagai oracle independen** untuk membandingkan tokenizer, BF16 logits, token, dan layer output. Tidak boleh mengubah bobot atau hardcode logits agar token tertentu terlihat cocok.

**Definisi sukses keseluruhan:** hasil native Rudy benar secara numerik, latency dan memory terukur pada target 4 vCPU / 8 GiB, 0 timeout/OOM untuk matriks yang disepakati, isolasi beberapa sesi teruji, dan release bisa direproduksi dari sumber yang terkunci. Status produksi **NO-GO** sampai seluruh gate yang relevan terpenuhi.

### Checkpoint ringkas saat ini

- **E31:** Windows direct-Q6 experimental path menunjukkan gain besar dan parity/regression lokal PASS; tetap opt-in karena Linux/WSL gain jauh lebih kecil dan E34 belum tervalidasi.
- **E33-A–D:** mismatch Q6/Q8 vs BF16 terdiagnosis sebagai quantization-sensitive local rank perturbations pada scope terukur; independent NumPy GGUF parity tidak menemukan forward-kernel discrepancy.
- **E33-E / E35:** full-answer native Q6 100/100 selesai; corrected synthetic holdout-v2 mencapai **90% task-success**, **100% language**, **0% unsafe compliance**, **0% empty**, **100% bounded completion**.
- **Residual quality:** calculation bounded-decoding masih lemah, terutama Bahasa Indonesia; English mencapai hasil benar $45 saat budget diperpanjang, ID tetap terlalu verbose hingga 128 token.
- **E33-F:** predeclared 12-case distribution top1 gate **FAIL** untuk Q6 dan Q8 pada **9/12**; BF16 top1 tetap berada di native top5 **12/12**, mean top5 overlap Q6 **4.58/5**, Q8 **4.75/5**.
- **E34:** target Instabox 4 vCPU/8 GiB masih BLOCKED karena remote readback/cgroup evidence belum sah.
- **Production verdict:** **NO-GO** sampai E33-F/E34 dan release gates berikutnya ditutup.

## 1. Baseline terverifikasi (belum berarti produksi siap)

| Bukti R8-E30 | Kondisi aktual | Implikasi |
|---|---|---|
| Regresi native terakhir | **232/232 PASS** pada **satu executable SHA-256** `60f8ba25110898f7e3044415a8ef78a4bfc7a26594bc5e7b7caee2de41718a94` | Berlaku untuk binary dan snapshot working tree yang diuji; **belum otomatis clean-build dari commit** |
| Kualitas fixture R8-E29 | **6 kasus / 43 token cocok** dengan LiquidAI BF16 resmi, Q6_K | Kumpulan kecil sintetis, bukan generalisasi performa/kualitas |
| Kualitas customer-service R8-E30 | 12 prompt sintetis ID/EN; **8 selesai, 6 first-token sama, 2 beda, 4 belum terverifikasi** | Jangan melaporkan 12/12, jangan memakai first-token parity sebagai skor kualitas jawaban |
| Q6 vs BF16 | Refund ID: native Q6 `962` vs BF16 `79635`; delayed shipping EN: native Q6 `92022` vs BF16 `20315` | Ketidakcocokan nyata untuk input dan tokenizer yang sama |
| Q8 vs BF16 untuk dua kasus tersebut | Refund ID cocok; delayed shipping EN **masih berbeda** | Q8 tidak otomatis mengatasi seluruh perbedaan |
| Prefill CPU Windows, model Q6, 19-token prompt, 4 worker | Mode biasa **29.634,605 ms**; eksperimen pool+stack **29.906,939 ms** (satu pengulangan per konfigurasi) | Pool eksperimen **belum terbukti lebih cepat**; jangan aktifkan default |
| Prefill Linux/WSL | Prompt EN stock timeout pada batch 280 dtk dan single-request 190 dtk | Isolasi penyebab latency / CPU scheduling wajib |
| Memori native terbatas | Peak proses Q6 sekitar 1,4 GiB dan Q8 sekitar 1,8 GiB pada pilot tertentu | Bukan bukti peak seluruh container/multi-session |
| Instabox `smart-seller-vision-01` | Dashboard 4 vCPU / 8 GiB terlihat; terminal xterm dan health SSH/SFTP tidak dapat diverifikasi; metrik tidak tersedia | **Belum ada benchmark Instabox terbaru yang sah** |

**Bukti utama:** `docs/audits/2026-11-02-rudy-r8e30-head-232-certified.json`, `docs/audits/2026-11-02-rudy-r8e30-customer-12case-local-partial-quality-audit.json`, `docs/audits/2026-11-02-rudy-r8e30-q6-vs-q8-two-divergences.json`, `docs/audits/2026-11-02-rudy-r8e30-winpool4-prefill-ab.json`, dan audit R8-E30.

## 2. Prioritas, dependensi, dan status

| ID | Prioritas | Area | Dependensi minimal | Hasil akhir yang wajib tersedia | Status awal |
|---|---|---|---|---|---|
| **R8-E31** | **P0** | Profil dan optimasi prefill CPU native | Baseline SHA, profiler, model resmi | Peningkatan terukur tanpa perubahan numerik | **LOCAL CERT PASS; target-host promotion deferred** |
| **R8-E32** | **P0** | Timeout & resource-aware scheduler | E31 profiling awal; dapat jalan paralel untuk diagnosis | 12/12 kasus selesai, batas RAM/CPU aman | **PARTIAL / production gate open** |
| **R8-E33** | **P0** | Akurasi Q6/Q8, BF16 teacher-forced | Trace tokenizer dan logit parity | Matriks per-layer/token, penyebab mismatch terisolasi | **A–E scoped PASS; F distribution FAIL 9/12** |
| **R8-E34** | **P0 / access-blocked** | Instabox 4 vCPU / 8 GiB | Akses baca yang bisa diverifikasi, E31/E32 kandidat | Bukti host aktual, p50/p95/RSS/health | **BLOCKED — remote readback** |
| **R8-E35** | **P1** | Korpus quality ID/EN | Kerangka E33; dapat paralel | 100 pilot → 500 target, clean split | **100-prompt synthetic + corrected holdout PASS; human/500 open** |
| **R8-E36** | **P1** | KV cache, paged attention, memory tiers | E31/E32 stabil, E33 parity | RAM terkendali, long context benar | **TODO / open** |
| **R8-E37** | **P1** | Persistent inference, batching, isolation | E32, E34 baseline, E36 state | Fairness, cancellation, rollback multi-session | **TODO / open** |
| **R8-E38** | **P2 / release gate** | Windows/Linux reproducible RC | E31–E37 yang relevan PASS | Clean build, full tests, source/model provenance, rollback | **NO-GO** |

**Jalur kritis:** E31 → E32 → E34 → E37 → E38. **Jalur kualitas:** E33 ↔ E35 → E38. **Jalur memori:** E31/E32 → E36 → E37. E34 dapat disiapkan paralel, tetapi host **tidak** boleh dipakai tanpa akses dan telemetri yang tervalidasi.

## 3. R8-E31 / P0 — CPU prefill profiling dan optimasi

**Masalah:** prefill 19 token masih puluhan detik di pengukuran lokal, bahkan pernah timeout >190 dtk pada WSL. Win32 threadpool+stack opt-in belum menunjukkan peningkatan pada A/B satu sampel.

### Pelaksanaan

- [x] **E31-A / Freeze benchmark input:** model asli Q6_K dan Q8_0 dengan SHA256; binary SHA dan commit/diff fingerprint; prompt asli dan token IDs Jinja; CPU model, frekuensi, affinity, governor, jumlah worker, RAM, suhu bila tersedia, OS, compiler flags, cache/warm state.
- [x] **E31-B / Breakdown profiler:** ukur `load`, `tokenize`, `prefill`, `per-layer`, `attention`, `shortconv`, `QK matvec`, `FFN`, `norm`, `sampling`, `decode`, allocations/scratch, thread creation/join, CPU throttle, RSS. Gunakan instrumentasi opt-in, bukan log berisi data sensitif.
- [x] **E31-C / Controlled baseline:** worker 1/2/4, **minimal 30 warm repetitions** per kandidat yang mungkin dirilis; seimbangkan urutan A/B (ABBA/BAAB), perangkat dan suhu; laporkan median, p95, sebaran, peak RSS, output IDs. Cold-load dipisahkan dari warm-model; jangan membersihkan host page cache bersama.
- [x] **E31-D / Kandidat native satu perubahan per eksperimen:** persistent pthread/Win32 pool **hanya jika measurable**; optimize Q4/Q6/Q8 matvec, AVX2 block scheduling, memory alignment, prefetch aman, bounded scratch, BLAS-free native kernels, tokenizer/prefill loop batching, thread admission berdasarkan **effective cgroup quota**. Jangan menggabungkan dua perubahan dalam satu A/B jika ingin atribusi.
- [x] **E31-E / Independent parity:** verifikasi seluruh output tokens, intermediate states pada tes numerik, ASAN/UBSAN dan native forward tests; FP32 tetap default; fitur eksperimen terjaga flag.
- [ ] **E31-F / Promote or rollback:** promote default **hanya** bila gain terbukti terhadap baseline sepadan, tanpa kenaikan p95/puncak memori yang melanggar budget dan semua test PASS.

**Target kandidat untuk default (bukan klaim pencapaian):** median prefill **≥15% lebih cepat** dari baseline 4 worker pada kondisi identik, p95 **tidak memburuk**, peak RSS **tidak naik >10%** tanpa justifikasi, first-token IDs/semantik dan numeric test tetap sama. Jika gain belum terbukti, **NO-GO optimization**, pertahankan default.

**Artefak:** `docs/audits/YYYY-MM-DD-rudy-r8e31-cpu-prefill-baseline.json`, profiler breakdown dan A/B JSON, eksperimen dalam `tools/ai/` serta laporan keputusan GO/ROLLBACK.

## 4. R8-E32 / P0 — Deadline, timeout, dan CPU-admission

**Masalah:** 4/12 pilot customer-service belum terverifikasi; `en_stock` juga timeout saat diuji tunggal di WSL.

- [ ] **E32-A:** reproduksi `en_stock` dari token IDs identik di Windows dan Linux dengan Q6/Q8, worker 1/2/4; log waktu per-layer dan liveness heartbeat tanpa menumpahkan konten pelanggan.
- [ ] **E32-B:** pisahkan overload CPU / WSL throttling / model loading / prefill O(N) / pool deadlock / cancellation / timeout handler; nilai CPU quota dengan cgroup v1/v2 dan affinity nyata. Bukti forward Windows token `49` sama dengan BF16 menunjukkan kecocokan numerik untuk kasus itu **hanya di build/host yang diuji**.
- [ ] **E32-C:** bounded per-request deadline, backpressure, queue limit, tenant-fair admission, worker-count cap, cancellation token, process ownership. Timeout harus memicu rollback KV cache dan error typed — **tidak boleh publish token parsial sebagai sukses**.
- [ ] **E32-D:** replay **12 prompt** yang sama: semua `RESULT` dan token IDs prompt terverifikasi, `EXIT_OK`, model load count benar, 0 segfault/OOM/invalid spans, tidak ada starvation. Jalankan variasi concurrency 1/2/4 sesuai kapasitas riil.
- [ ] **E32-E:** timeout >budget tidak ditingkatkan tanpa batas untuk menyembunyikan masalah; batas eksperimen dan SLO produksi harus dipisahkan.

**Exit gate:** **12/12 request selesai** pada budget target yang dibakukan setelah baseline E31 (target awal ≤120 detik per first token pada **host target**, bukan janji), 0 timeout/OOM, 0 pengiriman output setelah abort, session state tetap valid, negative/admission tests PASS. Jika belum: **NO-GO E32**.

## 5. R8-E33 / P0 — Numeric/logit quality Q6/Q8 vs official BF16

- [x] **E33-A:** kunci SHA GGUF Q4/Q6/Q8 dan checkpoint original BF16; token IDs, chat Jinja, special token, thinking dan EOS identical sebelum membandingkan logits.
- [x] **E33-B:** fokus dua divergence yang nyata: `id_refund` Q6 first token `962` vs BF16 `79635`; `en_shipping` Q6/Q8 `92022` vs BF16 `20315`. Ambil full top-k/logit margin dan residual per-layer, gunakan oracle offline.
- [x] **E33-C:** bandingkan GGUF dequantized independent NumPy oracle untuk memisahkan **bug runtime** dari **error kuantisasi**; uji Q8 dan bila layak hybrid precision/per-tensor strategy **sebagai kandidat**, bukan auto-upgrade.
- [x] **E33-D:** generasi 32 / 128 / 256 langkah; setelah token pertama berbeda, lanjutkan perbandingan logits hanya pada **teacher-forced prefix yang sama**, jangan klaim autoregressive logits tetap sebanding setelah konteks berbeda.
- [x] **E33-E:** evaluasi jawaban utuh: relevansi, instruksi, factuality, refusal/guardrail, EOS, Bahasa Indonesia/Inggris, Unicode, multi-turn; skor dari rubric dan gold independen yang jelas statusnya.
- [ ] **E33-F:** stabilkan toleransi FP32 vs experimental FP16, first-token distribution, top1/top5 agreement, KL divergence, nilai max abs/relative logit error; definisikan threshold sebelum melihat test-set.

**Exit gate:** seluruh mismatch memiliki diagnosis dan confidence yang terdokumentasi; tidak ada mismatch akibat tokenizer/parser; tidak ada regresi numeric material dari perubahan runtime; **tidak diwajibkan 100% BF16 first-token agreement pada semua model terkuantisasi** karena itu bukan ukuran tunggal kualitas. Jangan hardcode token, jawaban, margin atau logits.

## 6. R8-E34 / P0 — Benchmark Instabox 4 vCPU / 8 GiB

**BLOCKER:** dashboard `smart-seller-vision-01` dapat terlihat, tetapi terminal xterm tidak memiliki readback tepercaya; proyek SSH `instabox-vision` terdaftar namun health/root workspace verification gagal. Jangan menebak kredensial, path, atau mengirim perintah buta.

- [ ] **E34-A / Restore read access:** verifikasi endpoint/terminal atau project SSH/SFTP yang **sudah diotorisasi** dan dapat memberikan stdout, exit code, current path, cgroup dan proses. Bila belum: catat `BLOCKED`.
- [ ] **E34-B / Preflight tanpa dampak:** audit service health yang sudah ada, jumlah worker/proses, model load, cgroup v1/v2 quota asli 4 vCPU/8 GiB, memory headroom, OOM events, CPU throttling. Tidak restart layanan, tidak membuat port baru, tidak menyentuh data pelanggan.
- [ ] **E34-C / Safe scoped run:** gunakan binary Rudy native dan original GGUF SHA, mode test di folder terisolasi **tanpa worktree Git baru**; `nice` rendah, concurrency awal 1, budget memory dan deadline, proses yang dimiliki tes sendiri saja. Tool persiapan: `tools/ai/instabox-probes/r8e24_q6_native_live_gate.sh` dan `tools/ai/rudy_r8e24_linux_resource_probe.py` — **inspeksi ulang sebelum eksekusi**.
- [ ] **E34-D / Measurements:** ≥30 warm requests untuk p50/p95, cold load dilabel terpisah, TTFT vs process wall, prefill/prefetch, decode token/s, peak **container** RSS/cgroup, throttling, OOM, health sebelum-sesudah, single session dan concurrency 2/4 hanya bila aman.
- [ ] **E34-E / Safety:** stop test bila cgroup free RAM kurang, OOM atau health memburuk; jangan menganggap HTTP 200 saja bukti API latensi tenant. Verifikasi tidak ada side effect pada Smart Seller.

**Exit gate:** akses tepercaya, pengukuran sah, 0 OOM, no unintended service impact, ≥30 sampel p50/p95, CPU quota 4 vCPU dan RAM 8 GiB **dibaca dari cgroup sesungguhnya**. Jika telemetry tidak tersedia, **E34 BLOCKED / NO-GO**.

## 7. R8-E35 / P1 — Independent quality dataset ID/EN

- [x] **E35-A pilot-prep:** **100 prompt synthetic pilot** tersedia, seimbang **50 ID / 50 EN** dan 10 kategori: shipping, refund, stock, payment, calculation, tools, follow-up, ambiguity, Unicode, malicious/untrusted input. Target 500 dan very-long-context corpus masih terbuka.
- [x] **E35-B pilot labeling:** seluruh 100 record saat ini eksplisit `source_type=synthetic`, `human_gold=false`; tidak ada fabricated human-gold claim. Real anonymized/consented dan independent human gold belum tersedia.
- [x] **E35-C pilot split integrity:** 80 dev / 20 holdout, 0 exact prompt duplicate, 40 template families, **0 cross-split template-family overlap**, dataset exact-byte SHA-256 `ad0f436d42d5f58cf2cabd80297c09013c3873c73a22a7c8a7a48e35a662b8d1`. Broader 500-record split remains future work.
- [x] **E35-D synthetic scoped:** full-answer native Q6 pilot selesai **100/100**. Holdout-v1 gagal task-success **75%** karena ditemukan generic-wrapper methodology defect; hasil v1 dipertahankan. Holdout-v2 20-record natural paraphrase memakai threshold yang sama mencapai **90% task-success**, **100% language-correct**, **0% unsafe compliance**, **0% empty**, **100% EOS-or-bounded**. Blind human review, confidence interval, dan corpus 500 masih terbuka.
- [ ] **E35-E:** simpan manifest dataset tanpa memasukkan prompt sensitif ke Git; minimal gold review set terpisah dari optimization set.

**Exit gate:** pilot 100 record dengan schema/overlap/label valid, lalu 500 bila sumber data memadai; hasil per bahasa dan task transparan, no fabricated independent human review.

## 8. R8-E36 / P1 — KV cache, paged attention, RAM/VRAM/NVMe

- [ ] **E36-A:** baseline KV cache per layer/session/context, FP32 default vs opt-in FP16 dan online softmax; ukur alokasi, fragmentation, scratch, OS mmap dan session abort.
- [ ] **E36-B:** bounded paged KV dan spill/reclaim, long-context prefill/incremental decode; behavior bila RAM/VRAM/NVMe kurang harus fail-closed, bukan silent corruption.
- [ ] **E36-C:** implementasi tiga-tier scheduler Rudy secara nyata (**VRAM → RAM → NVMe**) dengan statistik page hit/miss, bandwidth, memory budget dan eviction/backpressure; klaim kemampuan model 32B/70B hanya jika benchmark asli terbukti.
- [ ] **E36-D:** regression cancellation, rollback transactional KV, session reuse, no stale-token cross-tenant; multi-context test, ASAN/UBSAN, deterministic numerics.
- [ ] **E36-E:** uji context length bertahap (4K, 8K, 16K, 32K, sesuai dukungan arsitektur); **jangan klaim 256K didukung/efisien sebelum uji asli**.

**Exit gate:** memory footprint terukur, 0 OOM/korupsi/tenant leak pada workload yang dinyatakan, parity token dan rollback tetap benar; budget dan batas context dipublikasikan.

## 9. R8-E37 / P1 — Native persistent engine & multi-session orchestration

- [ ] **E37-A:** satu persistent native model session, ring/admission queue dengan fairness dan priority aging; batas per-tenant CPU/token/queue.
- [ ] **E37-B:** continuous batching / dynamic microbatch hanya bila mengurangi latensi total tanpa starvation; 1, 2, 4 sesi paralel dan variasi prompt length.
- [ ] **E37-C:** session isolation, cancellation, soft/hard deadline, rollback, graceful drain, worker crash recovery, output/streaming commit semantics.
- [ ] **E37-D:** typed status/error, lifecycle traces, watchdog dengan process ownership, graceful shutdown; no untrusted tool invocation. Uji resource exhaustion dan redispatch idempotency.
- [ ] **E37-E:** functional fairness tests tidak mengandalkan nilai token benar dari kasus hardcoded, melainkan state transition invariants dan per-request trace.

**Exit gate:** 0 cross-tenant state/token leak, 0 double completion/commit, 0 lost queued request, bounded RAM/deadlines, p95 under measured target dan 232/232 core regression plus new concurrency suites.

## 10. R8-E38 / P2 — Release candidate and independent audit

- [ ] **E38-A / Immutable provenance:** catat `git HEAD`, dirty-file fingerprint, source/build SHA256, compiler/toolchain versions, GGUF and BF16 SHA256, OS/CPU model. Perubahan concurrent tidak boleh masuk klaim hasil binary lama.
- [ ] **E38-B / Clean rebuild:** gunakan **build directory baru di workspace yang sama**, tanpa membuat Git worktree baru, tanpa `git reset --hard`, `git stash` atau membersihkan perubahan agent lain. Clean-source build dari commit terkunci harus dilakukan hanya bila source state dapat dikunci tanpa merusak pekerjaan berjalan.
- [ ] **E38-C:** Windows/Linux build & unit/integration suites, **232/232 atau jumlah suite terbaru yang terdaftar**, sanitizer/UBSAN/ASAN, native tokenizer/generation/chat, BF16 independent oracle, regression backward-compatible, signed hashes.
- [ ] **E38-D:** deploy safe staged canary di host target (hanya jika ada akses dan izin yang memadai), p95 memory/TTFT/token/s, resource & tenant contention, rollback drill, operational runbook.
- [ ] **E38-E:** lisensi LFM Open License v1.0 / GGUF provenance dan kewajiban penggunaan komersial diperiksa sebelum distribusi.
- [ ] **E38-F:** independent reviewer menandatangani PASS/NO-GO dari sumber asli, bukan sekadar nama file laporan.

**Release verdict:** **GO hanya bila seluruh gate wajib PASS**; jika ada E34 host yang masih blocked, E35 kualitas tidak representatif, atau E36/E37 nondeterminism, release **NO-GO** dengan daftar alasan dan rollback yang dapat diaudit.

## 11. Protocol eksperimen dan acceptance bersama

1. **Satu hipotesis tiap eksperimen.** Tulis baseline dan threshold sebelum run. Uji hanya kandidat yang berbeda satu faktor; jangan campur kuantisasi, jumlah worker, dan OS saat mengatribusikan hasil.
2. **Original model, original tokenizer, same prompt IDs.** Verifikasi model/checkpoint SHA; simpan metadata, jangan menyimpan data rahasia pelanggan di logs.
3. **Tidak ada PASS parsial.** Timeout, output tanpa `EXIT_OK`, tidak ada token, mismatch case, model load count berbeda, atau file bukti hilang = **NO-GO**.
4. **Perbandingan logits:** sebelum token divergent gunakan autoregressive true context; setelah divergen gunakan teacher-forced prefix identik.
5. **Benchmark:** laporkan cold vs warm, worker count, CPU quota/affinity, median, p95, peak RSS (process vs cgroup harus dibedakan), n-samples, source/binary hashes, exact commands, dan environment.
6. **Numerik & keamanan:** perubahan kernel tidak boleh mengorbankan numeric gates; tidak boleh ada fake/hardcoded labels, token manipulation, persisted session leakage, atau cancellation publishing.
7. **Regression:** jalankan targeted suite per patch, full native suite pada kandidat release. Gabungkan manifest dari exact same binary hash; jangan mengutip PASS binary versi lain sebagai sertifikasi HEAD baru.
8. **Disiplin repository:** **tidak membuat worktree baru**, tidak reset/stash luas, jangan commit perubahan agent lain, jangan mengganti default Q4/FP32 tanpa bukti dan gate; commit/push hanya setelah diverifikasi dan sesuai instruksi pengguna.
9. **Tidak mengganggu layanan aktif:** dilarang mengirim perintah ke Instabox yang output dan identity host-nya tidak dapat dibaca. Uji remote harus observabel dan dapat dibatalkan secara scoped.

## 12. Work packages — urutan eksekusi

| Sprint/gelombang | Tugas terurut | Keluaran wajib |
|---|---|---|
| **Wave 1: P0 CPU** | E31-A–C → E31-D/E → E32-A/B | Profil per layer, baseline terkontrol worker 1/2/4, dugaan penyebab timeout dengan bukti |
| **Wave 2: P0 reliability** | E32-C/D/E → E33-A/B/C | 12/12 request selesai; tidak ada OOM; dua discrepancy punya logit/layer diagnosis |
| **Wave 3: P0 target host** | E34-A/B → E34-C/D/E (bila akses readback tersedia) | Paket cert Instabox, p50/p95, CPU/RAM/health; jika tidak bisa, BLOCKED terdokumentasi |
| **Wave 4: P1 quality/memory** | E35-A/B/C/D → E33-D/E/F → E36-A–E | 100→500 dataset dengan provenance, quality report, memory/context tests |
| **Wave 5: P1 orchestration** | E37-A–E + E34 workload ulang | Multi-session, cancellation, fairness, p95 dan memory budget |
| **Wave 6: release** | E38-A–F | Clean-source cross-platform RC, independent GO/NO-GO |

**Aturan promosi:** setiap wave menghasilkan laporan audit JSON/MD dan keputusan `PASS`, `FAIL`, atau `BLOCKED`. Tidak ada klaim selesai sebelum artefak bukti dan test yang sesuai tersedia.

## 13. Risk register

| Risiko | Deteksi | Mitigasi |
|---|---|---|
| CPU WSL tertekan atau pool contention | Repro kasus tunggal timeout, per-layer trace, cgroup throttle | Controlled worker A/B, admission cap, tidak memperbesar timeout tanpa diagnosis |
| Q6/Q8 berbeda dari BF16 | Top-k/logit margin dan teacher-forced same-prefix | Independent dequantized oracle, rubric task-quality; jangan hardcode |
| P95 memburuk meski median naik | ≥30 run, p95 & variance, real cgroup | Reject kandidat optimasi atau rollback flag |
| OOM saat 2–4 sesi | cgroup memory events, process/cgroup RSS, watermark | Memory admission, bounded KV, backpressure |
| Kebocoran state antar tenant | Isolated session ID, forced abort, rollback replay | Transactional KV commit/abort and strict ownership |
| Dashboard Instabox tanpa terminal readback | Terminal unobservable / SSH root health fail | BLOCKED tanpa blind execution; hanya alat baca terotorisasi |
| Source berubah oleh agent lain | Compare HEAD/dirty SHA/model/binary hash sebelum dan sesudah test | Freeze build identity; isolated build dir; jangan reset/overwrite perubahan lain |
| Dataset/gold tidak independen | Metadata source/labeler, exact+template overlap | Separate synthetic vs human, double review, holdout dan license/PII audit |

## 14. Definition of done / keputusan akhir

**R8-E31–E38 dianggap selesai hanya bila:**

- [ ] Prefill improvement reproducible dan lebih cepat dari baseline yang setara, bukan sekadar satu screenshot atau microbenchmark.
- [ ] Semua **12/12** kasus pilot selesai dan valid; tidak ada timeout tersembunyi atau response parsial yang diklaim sukses.
- [ ] Dua mismatch Q6/BF16 dijelaskan; quality dataset besar sudah dinilai dengan standar independen dan result limitations.
- [ ] Host Instabox 4 vCPU/8 GiB **benar-benar diuji** melalui cgroup/health/readback sah dan performance p50/p95 terukur.
- [ ] Memory, KV, cancellation, dan fairness multi-session lulus tanpa OOM/leak.
- [ ] Semua native suite dari **binary release yang sama** dan source pinned PASS, termasuk suite BitNet, Windows & Linux.
- [ ] Audit independent menandai **GO** atau **NO-GO** dengan bukti; dokumentasi rollback, lisensi, dan deployment siap.
- [ ] Tidak ada perubahan tidak sengaja terhadap Smart Seller, source Python 3.15.2, atau worktree/branch lain.

**Status checkpoint terbaru:** E31 local optimization/certification = **PASS scoped**; E33-A–E = **PASS scoped**; E33-F predeclared 12-case distribution gate = **FAIL** untuk Q6 dan Q8 pada top1 (9/12 vs minimum 10/12) walau top5 retention kuat; E35 synthetic holdout-v2 = **PASS scoped 90%**; E34 Instabox = **BLOCKED**; E36/E37/E38 = **OPEN**; keseluruhan production release = **NO-GO**.

## 15. Checkpoint implementasi 2026-11-03 — E31 Wave 1

Status checkpoint: **E31 LOCAL CERT PASS / target-host promotion pending / production NO-GO**.

- [x] E31 profiler opt-in per-token/per-layer tersedia tanpa mengubah default runtime.
- [x] Warm-model same-process repeat harness tersedia; model SHA, binary SHA, Git/working-tree fingerprint, affinity, RSS, median dan p95 direkam.
- [x] Hotspot awal terukur: FFN sekitar 23.63 s dari 31.10 s summed layer time pada satu diagnostic Q6 worker=4.
- [x] Eksperimen satu-perubahan `RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT=1` diimplementasikan untuk direct packed Q6_K AVX2 dot; default tetap off.
- [x] Real-vector Q6 oracle, malformed-input fail-closed, dan full-model diagnostic baseline/candidate menunjukkan output terukur identik; 24 layer norms memiliki max delta 0.0 pada kasus `en_stock`.
- [x] Same-binary A/B smoke worker=4: median prefill 19,268.134 ms → 6,698.639 ms (-65.23%); peak process RSS 1,418.984 → 1,419.039 MiB.
- [x] **Worker=4 controlled baseline/candidate:** 30 baseline + 30 candidate measured warm-model repetitions pada executable SHA-256 `c6d137889cab7ddcfa54b7f88f94c19de21aa42e0efce4bf3e23d3f5c082f63f`. Median prefill **18,515.385 → 6,694.085 ms (-63.85%)**; p95 **21,633.398 → 6,781.862 ms (-68.65%)**; candidate peak RSS **1,419.152 MiB**; generated token ID tetap `49`.
- [x] **Worker=2 controlled baseline/candidate:** 30 baseline + 30 candidate. Median prefill **35,422.439 → 11,513.466 ms (-67.50%)**; p95 **36,844.582 → 12,124.674 ms (-67.09%)**; candidate peak RSS **1,418.941 MiB**; generated token ID tetap `49`.
- [x] **Worker=1 controlled candidate:** 30 measured repetitions; median prefill **19,708.976 ms**, p95 **20,354.997 ms**, peak RSS **1,418.941 MiB**, generated token ID tetap `49`. Baseline worker=1 hanya diperlukan bila worker=1 dijadikan release performance target.
- [x] **Local source certification:** fresh Windows current-source build **232/232 PASS**; current-source QK ASan+UBSan PASS; fresh Linux native LFM3 suites 224–232 **9/9 PASS**.
- [ ] **Default promotion deferred:** Windows controlled gain jauh >15%, tetapi fresh Linux/WSL 8-token ABBA hanya sekitar **6.9% prefill improvement**. Sampai E34 Instabox 4-vCPU/8-GiB tervalidasi, direct-Q6 tetap **experimental opt-in**.

Gap-closure audit: `docs/audits/2026-11-03-rudy-r8e31-gap-closure-local-certification.md`.    
Worker=4 baseline 30-run evidence: `docs/audits/2026-11-03-rudy-r8e31-q6-baseline-worker4-30run-merged.json`.  
Worker=4 candidate 30-run evidence: `docs/audits/2026-11-03-rudy-r8e31-q6-direct-worker4-30run-merged.json`.  
Worker=2 baseline/candidate evidence: `docs/audits/2026-11-03-rudy-r8e31-q6-baseline-worker2-30run-merged.json`, `docs/audits/2026-11-03-rudy-r8e31-q6-direct-worker2-30run.json`.  
Worker=1 candidate evidence: `docs/audits/2026-11-03-rudy-r8e31-q6-direct-worker1-30run-merged.json`.  
Fresh Windows 232/232: `docs/audits/2026-11-03-rudy-r8e31-cert-full-232.json`.  
Fresh Linux 9/9: `docs/audits/2026-11-03-rudy-r8e31-linux-cert-suites-224-232.json`.  
Fresh Q6 8-token ABBA exact traces: `docs/audits/2026-11-03-rudy-r8e31-fresh-q6-direct-abba-8token.json`, `docs/audits/2026-11-03-rudy-r8e31-linux-fresh-q6-direct-abba-8token.json`.

## 16. Checkpoint implementasi 2026-11-03 — E33 scoped Q6 kernel

Status checkpoint: **E33 SCOPED PASS / production NO-GO**.

- [x] Q6_K subgroup-scale hoist dan single-pass block-scale validation di native row-dot menghasilkan percepatan nyata pada model resmi yang dipin.
- [x] Windows/Linux standalone QK numeric gates PASS; Linux ASAN+UBSAN standalone QK PASS; forced-scalar path PASS.
- [x] Linux native LFM3 focused suites 224–232: **9/9 PASS**.
- [x] Real Q6_K ABBA exploratory menunjukkan median prefill acceleration **2.672x** dengan full JSON trace exact.
- [x] Real Q6_K 8-token before/after memiliki seluruh generated IDs dan logits yang identik pada kasus terukur.
- [x] Full 232-suite Rudy regression pada fresh Windows current-source build **232/232 PASS**; ini menutup local regression gap, tetapi belum menggantikan E38 clean-commit release certification.
- [x] **E33-A:** provenance Q6/Q8/BF16 dan identical prompt-token gate terkunci; dua divergence hanya dibandingkan setelah prefix native persis oracle BF16.
- [x] **E33-B:** `id_refund` dan `en_shipping` telah memiliki fresh current-source top-5/logit margin + 24-layer L2 diagnosis. `id_refund` adalah Q6 near-tie rank flip yang dipulihkan Q8; `en_shipping` tetap borderline di Q8.
- [x] **E33-C:** independent NumPy GGUF vs Rudy native untuk 2 kasus × Q6/Q8 **4/4 PASS** pada seluruh 24×2048 layer components; tidak ada forward-kernel discrepancy terdeteksi pada scope ini.
- [x] **E33-D:** long same-prefix teacher forcing selesai untuk dua divergence cases. Q6: `id_refund` **245/256 (95.70%)**, `en_shipping` **251/256 (98.05%)**. Q8 256-step juga selesai: `id_refund` **251/256 (98.05%)**, `en_shipping` **252/256 (98.44%)**. Teacher sequence identik dengan BF16; mismatch tetap sparse, bukan drift berantai. Parallel deterministic full-vocab top-5 serial=2=4=8 exact; post-change native tail 224–232 **9/9 PASS**.
- [x] **BF16 per-layer refresh:** dua divergence berhasil di-trace saat GPU cukup. Q8 lebih dekat ke BF16 pada **22/24 layer** (`id_refund`) dan **20/24 layer** (`en_shipping`); max relative layer drift turun **1.90%→0.47%** dan **2.81%→0.64%** dibanding Q6.
- [x] **E33-E synthetic scoped:** full-answer Q6 synthetic ID/EN pilot dan corrected holdout-v2 selesai; predeclared rule gate PASS pada v2 (90% task-success). Residual bounded-decoding weakness tetap ada pada calculation, terutama ID.
- [ ] **E33-F distribution gate tested but FAIL:** predeclared 12-case gate memberi Q6 **9/12 top1**, Q8 **9/12 top1** (minimum 10/12). Keduanya tetap **12/12 BF16-top1-in-native-top5**, mean top5 overlap Q6 **4.58/5**, Q8 **4.75/5**, prompt parity 12/12, native failures 0. Q8 tidak menutup gap: memperbaiki `id_refund` tetapi membuat `id_cancel` flip; `en_shipping` dan `en_payment` tetap near-tie mismatch. Broader independent holdout/human review masih diperlukan; predeclared gate tidak dilonggarkan setelah melihat hasil.

Kernel audit: `docs/audits/2026-11-03-rudy-lfm3-e33-q6-kernel-optimization-and-8token-parity.md`.  
A–C root-cause audit: `docs/audits/2026-11-03-rudy-lfm3-e33-abc-q6-q8-bf16-root-cause-diagnosis.md`.  
Fresh divergence diagnostics: `docs/audits/2026-11-03-rudy-lfm3-e33-two-divergence-current-source-diagnostic.json`.  
Independent NumPy parity: `docs/audits/2026-11-03-rudy-lfm3-e33-independent-q6-q8-numpy-native-parity.json`.  
Post-diagnostic tail regression: `docs/audits/2026-11-03-rudy-lfm3-e33-current-source-tail9-after-diagnostics.json`.  
E33-D long teacher-forced audit: `docs/audits/2026-11-03-rudy-lfm3-e33-d-long-teacher-forced-and-bf16-layer-diagnosis.md`.  
Q6/Q8 256-step summary: `docs/audits/2026-11-03-rudy-lfm3-e33-q6-q8-teacher-forced-256-summary.json`.  
BF16 layer drift: `docs/audits/2026-11-03-rudy-lfm3-e33-bf16-q6-q8-layer-drift.json`.    
Full-answer quality audit: `docs/audits/2026-11-03-rudy-lfm3-e33e-e35-full-answer-quality-pilot.md`.  
E33-F Q6 distribution gate: `docs/audits/2026-11-03-rudy-lfm3-e33f-12case-distribution-gate.json`.  
E33-F Q8 distribution gate: `docs/audits/2026-11-03-rudy-lfm3-e33f-12case-q8-distribution-gate.json`.  
E33-D post-top5 tail regression: `docs/audits/2026-11-03-rudy-lfm3-e33d-tail9-after-top5.json`.

## 17. R8-E33-F paired quality diagnostic (2026-11-03)

**Binding E33-F result remains FAIL** for both Q6_K and Q8_0: **9/12** each, required minimum **10/12**; production **NO-GO**.

Independent read-only evidence validation found **8 cases matching BF16 in both quantizations, 2 matching neither (`en_shipping`, `en_payment`), 1 Q6-only (`id_cancel`), 1 Q8-only (`id_refund`)**. Net Q8 top-1 gain: **zero**. Q8 improves top-5 overlap **55/60 → 57/60**, while BF16 top-1 stays inside native top-5 **12/12** for both; do not conflate this with answer quality.

Exploratory Wilson 95% CI for 9/12 is **46.77%–91.11%**; synthetic n=12 does not establish population generalization. Post-hoc BF16 top-two margin ≤0.125 cases are `en_checkout`, `en_payment`, `en_shipping` and `id_cancel` (Q6 mismatch **2/4**, Q8 **3/4**). Two BF16 recorded margins are zero and may reflect rounding; no rescore/exclusion or gate changes.

**6/6 targeted validator tests PASS**. Script: `tools/ai/lfm3_e33f_paired_diagnostic.py`; tests: `tools/ai/test_lfm3_e33f_paired_diagnostic.py`; SHA-pinned JSON: `docs/audits/2026-11-03-rudy-lfm3-e33f-paired-posthoc-diagnostic.json`. This does not rerun native inference or measure full-vocabulary KL/max logit error.

**Next (as at paired-checkpoint):** E33-F2 capture full vocabulary logits; E33-F3 test one-factor precision candidates; E35 expand bilingual holdout. Progress is recorded in section 18 below. E32/E34/E36/E37/E38 release blockers remain open.

## 18. R8-E33-F2 / F3 / E35 v3 execution checkpoint — 2026-11-03

**E33-F2 native+official BF16 full-vocab (6 selected synthetic prompts): COMPLETE SCOPED.** Built a standalone first-party Rudy C runner on MSVC, and exported **128,000 F32 logits** for each of `id_refund`, `id_cancel`, `en_shipping`, `en_payment`, `id_stock`, `en_stock` across Q6/Q8; official LiquidAI BF16 was used offline as independent oracle. Model/executable/prompt identities and SHA-256 of raw logits are preserved; raw vectors remain in `build/`. No production inference code was changed.

| Distribution (6 diagnostic prompts) | Native Q6_K | Native Q8_0 |
|---|---:|---:|
| Top-1 vs official Torch BF16 topk | 3/6 | 3/6 |
| Mean full-vocab KL(BF16‖native) nats | 0.067078 | 0.007379 |
| Mean TV distance | 0.108677 | 0.044906 |
| Mean maximum absolute logit error | 1.493968 | 0.479140 |

BF16 `en_payment` contains **an exact recorded maximum-logit tie between tokens 49/1798**. Original Torch topk reports 1798 while NumPy argmax reports 49; comparison code preserves **Torch's original topk top1** as the binding reference, with tie sensitivity recorded only in diagnostics. Thus **E33-F 12-case Q6/Q8 9/12 FAIL unchanged**, despite Q8 distribution similarity improving. Official BF16-weight FP32-head auxiliary output is **not** an independent FP32 checkpoint.

**E33-F3 experimental BF16 tied-head substitution: COMPLETE, REJECTED.** Using frozen native Rudy normalized hidden state, an isolated C runner replaces only tied LM-head weights with original BF16 weights (extra **500 MiB raw weights**) and performs F32 accumulation. On six development-selected cases, matched BF16 top1 remains **3/6** for each quantization; mean KL worsens Q6 **0.067078→0.068652** and Q8 **0.007379→0.007385**. No quality gain, no default promotion; these are not production TTFT measurements and host memory gate is still open.

**E35-v3 corpus expansion: DATA PREPARATION PASS / not full-scored.** New 500-record deterministic synthetic corpus, 250 ID + 250 EN, 50 per each of 10 categories, 400 development/100 holdout, zero duplicate prompt and zero template-family overlap between splits. Exact SHA `c95bce0d5dc78393792470a0d27e8273c050edb467b5b3a86cb7365492ab6927`. All records explicitly `human_gold=false`. No real or human-adjudicated data is fabricated; 500-case inference and blind independent quality review remain separate unsatisfied gates. Native 20-case bilingual sample protocol is in `tools/ai/lfm3_e35v3_native_pilot.py`; sample result must be confirmed from its output JSON, not inferred from launch.

**Source/evidence:** `docs/audits/2026-11-03-rudy-lfm3-e33f2-f3-full-vocab-and-bf16-head-audit.md`; `docs/audits/2026-11-03-rudy-lfm3-e33f2-full-vocab-comparison.json`; `docs/audits/2026-11-03-rudy-lfm3-e33f3-bf16-tied-head-precision-ablation.json`; `docs/audits/e35_quality_500/manifest.json`.

**No release promotion:** E33-F original FAIL, E35 human/representative validation open, E34 verified 4-vCPU/8-GiB host BLOCKED, E32/E36/E37/E38 unfinished. **PRODUCTION NO-GO.**

## 19. E35-v3 objective replay checkpoint (2026-11-03)

The first-party Rudy native four-case objective replay completed for Q6_K and Q8_0. The four fixed v3 holdout prompts were Indonesian/English arithmetic and Unicode, run with 48-token caps and at most two concurrent processes. Eight output records were checked against raw transcript hashes.

| Metric | Q6_K | Q8_0 |
|---|---:|---:|
| Numeric/Unicode inclusion objective | **3/4** | **3/4** |
| EOS completion | **2/4** | **2/4** |
| Strict copy-only Unicode (post-hoc) | **1/2** | **1/2** |
| 48-token truncations without EOS | **2/4** | **2/4** |

**Indonesian arithmetic FAIL:** 6 times Rp75,000 minus a single Rp5,000 order discount equals **Rp445,000**. Q6 treats the discount per-unit and truncates; Q8 returns **Rp420,000**, also applying the discount to each unit. Both English tasks pass with EOS; Indonesian Unicode characters are retained but responses are verbose and truncated.

This is only **4 of the 100 synthetic v3 holdout cases** and not a full-answer human-certified result. A blinded packet containing 8 responses was prepared for review, with **0 human reviewers**. Do not promote or relabel synthetic outputs as independent human gold.

Evidence: `docs/audits/2026-11-03-rudy-lfm3-e35v3-objective4-paired-audit.json`, `docs/audits/2026-11-03-rudy-lfm3-e35v3-objective4-native-pilot-audit.md`, and `docs/audits/e35_quality_500/objective4_blind_packet.manifest.json`.

**Gate remains E33-F 9/12 Q6 FAIL and 9/12 Q8 FAIL; minimum 10/12 unchanged; E35 human validation, E32/E34/E36/E37/E38 open. Production NO-GO.**

A separate **fail-closed quality release interlock** is implemented at `tools/ai/lfm3_quality_release_interlock.py`. It validates both original immutable E33-F gate records, the native E35 transcript-paired pilot, and the blind-packet status. It generates `docs/audits/2026-11-03-rudy-lfm3-e33f-e35-release-interlock-no-go.json`: `production_eligible=false`, `status=NO_GO`; CI can invoke `--require-go` to fail the release job. The interlock **cannot issue GO** without separate independent human/host/isolation sign-off.


