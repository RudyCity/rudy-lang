# Rudy Lang RML26 — replay enam kegagalan top-1 LFM3 terhadap BF16

**Tanggal:** 2026-11-04 (WIB)
**Repository:** `G:\project\rudy-lang`, branch `master`
**Snapshot sumber:** `51858369add30878950a65791c675681779c0bf8`
**Keputusan:** **NO-GO kualitas model / jangan ubah release gate E33-F.**

## Tujuan dan batasan

Mengulang **hanya enam pasangan quant-kasus yang sebelumnya gagal** dalam dataset 12 kasus E33-F: tiga untuk Q6_K dan tiga untuk Q8_0. Ini bukan eksperimen penuh 12 kasus baru, bukan klaim kualitas jawaban menyeluruh, dan bukan blind human-gold. Model BF16 tidak di-finetune, model GGUF tidak ditulis ulang, dan tidak ada koreksi token, logit bias, fallback berbasis prompt, atau perubahan threshold.

Runtime: fresh Windows native Rudy test binary SHA256 `3adb5fea2ec04719853809af7a623e42f94faac223789f13a0c4a334a3217b15`. Model Q6_K SHA256 `54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`, Q8_0 SHA256 `8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6`; semuanya diperiksa sebelum pengujian. Oracle BF16 dari `docs/audits/2026-11-02-rudy-r8e30-12case-official-bf16-first-token.json` menggunakan model SHA256 `135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330`.

Setiap kasus menggunakan prompt-token ID yang diverifikasi persis sama dengan oracle, satu token greedy tanpa stop pada EOS, tanpa Q6 direct-dot eksperimen, dan 4 worker. Semua proses mengembalikan exit code 0, footer suite PASS, tanpa SKIP; trace top-5 serta logit kandidat resmi dicatat.

## Hasil replay RML26

| Quant | Kasus | BF16 top-1 ID | Native top-1 ID | Margin top-2 BF16 | Margin top-2 native | Overlap top-5 |
|---|---|---:|---:|---:|---:|---:|
| Q6_K | id_refund | 79635 | 962 | 0.375 | 0.01578 | 5/5 |
| Q6_K | en_shipping | 20315 | 92022 | 0.0625 | 0.73517 | 4/5 |
| Q6_K | en_payment | 1798 | 49 | 0.0 | 0.03133 | 5/5 |
| Q8_0 | id_cancel | 56 | 79635 | 0.0625 | 0.08128 | 5/5 |
| Q8_0 | en_shipping | 20315 | 92022 | 0.0625 | 0.03330 | 4/5 |
| Q8_0 | en_payment | 1798 | 49 | 0.0 | 0.32363 | 4/5 |

**Semua enam kegagalan top-1 berhasil direproduksi** pada binary terbaru. BF16 top-1 tetap muncul dalam **top-5 native pada 6/6 kasus**. Jumlah kandidat top-5 yang tetap sama adalah 14/15 Q6_K dan 13/15 Q8_0 untuk subset ini, bukan rerata global dataset 12 kasus.

`en_payment` menunjukkan margin BF16 **0.0 pada angka BF16 yang disimpan**. Ini tidak membuktikan tie pada nilai FP32 sebelum pembulatan dan tidak boleh digunakan untuk mengganti acuan top-1. `en_shipping` Q6_K memiliki margin native cukup besar (0.73517), sehingga seluruh kasus tidak dapat dijelaskan sebagai *native tie* semata.

## Hubungan dengan quality gate yang dibekukan

E33-F 12 kasus sebelumnya: Q6_K **9/12 FAIL**, Q8_0 **9/12 FAIL** dengan minimum predeclared **10/12**, token prompt 12/12 tepat, BF16 top-1 ada di native top-5 12/12, tidak ada runtime failure. RML26 hanya mengulang tiga kegagalan per quant sehingga **tidak menerbitkan skor 12 kasus baru**, tidak menghitung 9/12 menjadi 12 kasus segar, dan tidak melonggarkan ambang.

Temuan sesuai dengan perturbasi ranking akibat presisi/kuantisasi, namun RML26 **belum mengisolasi penyebab eksak**: audit ini tidak membandingkan ulang setiap layer native dengan model BF16 independen. Pemeriksaan NumPy/native dari E33 sebelumnya adalah bukti lain, bukan bagian otomatis dari RML26.

## Evidence dan reproduksi

- Evidence ringkas tervalidasi: `docs/audits/2026-11-04-rudy-rml26-lfm3-locked-first-token-divergence-evidence.json`.
- Raw replay dan trace per kasus: `docs/audits/2026-11-04-rudy-rml26-locked-replay-raw.zip` (enam JSON, enam log, dan manifest replay lengkap, raw bytes dipertahankan).
- Utilitas validasi *fail-closed*: `tools/ai/rml26_lfm3_divergence_audit.py`, menerima path replay/oracle/gate dari argumen CLI.
- `tools/ai/test_rml26_lfm3_divergence_audit.py`: 7/7 tes PASS, mencakup pencegahan data hilang/duplikat, identitas BF16 berubah, overlap top-5 palsu, threshold yang diubah, serta release gate ilegal.
- Receipt lokal original di ignored `build/rml26-lfm3-divergence-replay/`, berisi raw stdout/trace sebelum disalin ke audit; checksum setiap trace dan log tersimpan pada evidence JSON.

## Langkah pengembangan berikutnya

1. Jalankan *differential* layer-by-layer quantized Rudy vs oracle numerik independen dan BF16 (dengan source/weight/tokenizer dikunci), mulai dari `en_shipping` dan `en_payment`. Identifikasi titik pertama selisih, jangan menebak.
2. Evaluasi jawaban lengkap pada holdout independen ID/EN secara blind dan tandai hasil human review. Top-1 parity saja tidak mewakili kegunaan jawaban.
3. Pertahankan tidak ada logit bias khusus token, aturan berbasis prompt, atau pengubahan threshold hanya untuk mempercantik benchmark.
4. Uji target memori, worker fairness, cancellation, dan latency 4 vCPU/8 GiB sebelum rilis.

**Release LFM3 tetap NO-GO.** RML25 regresi BitNet/LFM3 PASS membuktikan runtime dalam cakupan uji, bukan lulus quality gate BF16 ini.
