# AGENTS.md — JADE NextGen v2 Experiment (`experiments/jade_nextgen_v2/`)

> Aturan kerja wajib untuk setiap coding di folder eksperimen ini.
> Selaras dengan `AGENTS.md` repo induk (RudyLang). Bila bertentangan,
> `AGENTS.md` repo induk yang menang untuk perubahan `src/`/`include/`.

---

## 1. Best Practice (wajib tiap perubahan kode)

- **Portabel & eksplisit**: tulis `.rdy` yang jalan di `rudy.exe` Windows
  (`.\build\Release\rudy.exe <file>`); tanpa path absolut mesin-spesifik
  kecuali konstanta `*_PATH` di satu tempat teratas file.
- **Jujur apa adanya (AGENTS.md §1.F repo)**: dilarang mock/fake benchmark.
  Setiap angka (loss, latency, skor) harus hasil run nyata + file log di `logs/`.
- **Deterministik & reproducible**: cantumkan seed/konfig, simpan dataset ke
  `datasets/`, checkpoint ke `checkpoints/`, log ke `logs/`.
- **Error handling**: validasi input (file exists, format), pesan error jelas
  dengan nama file + langkah reproduksi.
- **Nol regresi**: setiap tahap punya `stageN_*.rdy` test yang lolos sebelum lanjut.

## 2. Modular (separation of concerns)

- Satu file = satu tanggung jawab:
  - `qwen_tokenizer.rdy` — bridge tokenizer Qwen 248.320 (utama).
  - `jade_tokenizer.rdy` — fallback BPE Indonesia offline (1280).
  - `model_v2.rdy` — definisi arsitektur NextGen v2 (nanti).
  - `train_*.rdy` — loop training per tahap (nanti).
  - `eval_*.rdy` — evaluasi benchmark (nanti).
  - `stageN_*_test.rdy` — verifikasi tiap tahap.
- Kode bersama ditaruh di modul, bukan copy-paste antar file.
- Dilarang import sirkular antar modul eksperimen.

## 3. Maintainability (keterbacaan jangka panjang)

- Header tiap file: tujuan, sumber data/desain, status tahap.
- Nama jelas (`encode`/`decode`/`vocab_size`), bukan singkatan samar.
- Komentar menjelaskan *mengapa*, bukan mengulang *apa*.
- `README.md` folder ini selalu sinkron dengan status tahap (TODO → SELESAI).
- Setiap keputusan desain non-trivial dicatat di `CHANGELOG.md` folder ini.

## 4. Scalable (tumbuh tanpa rewrite)

- Tier arsitektur eksplisit: `tiny` (dim 256/4 blok) → `base` → `large`.
- Dataset dibaca streaming/chunked (batas string C!), tidak load-all file besar.
- Tokenizer live-bridge (tanpa load 8.5 MB vocab ke memori).
- Checkpoint resume-safe (nomor tahap + baris terakhir) untuk run berjam-jam.

## 5. Batas 1.000 baris per file (keras)

- Maksimal **1.000 baris per file** (`<= 1000 LOC`), mengikuti standar repo.
- Bila mendekati 800 baris → pecah modul sekarang, jangan tunggu 1.000.
- Pengecualian repo (tabel konstanta murni) tetap berlaku.
- Verifikasi: hitung baris tiap file sebelum commit (`Measure-Object -Line`).

## 6. Workflow wajib tiap perubahan (experiment-track)

```text
1. Implement (kecil, satu tahap) → 2. Run test tahap → 3. Update README/CHANGELOG
   folder ini + VERSION → 4. Cek ≤1000 LOC → 5. Git commit (conventional)
```

- **Commit selalu** (`feat(experiment-jadev2): ...`, `fix(...)`, `docs(...)`,
  `test(...)`). Satu commit = satu langkah logis, pesan jelas + hasil run.
- **Versioning eksperimen** di `VERSION` + `CHANGELOG.md` folder ini
  (format `0.x.y`: minor = tahap baru, patch = fix dalam tahap).
- **DILARANG bump `RUDY_VERSION` / `CHANGELOG.md` / `README.md` repo induk**
  untuk perubahan murni eksperimen (repo AGENTS.md §1.F: `.rdy`/docs-only
  tidak boleh trigger build/bump). Bump repo **hanya** saat promosi ke
  `stdlib/`/`src/`/`include/` — saat itu ikuti full 6-step workflow repo
  (build + `rudy_test.exe` + version_check + bump + changelog + commit).

## 7. Checklist sebelum commit

- [ ] Test tahap lolos via `rudy.exe` (output nyata, bukan mock).
- [ ] Semua file baru ≤ 1.000 baris.
- [ ] `README.md` status tahap akurat.
- [ ] `CHANGELOG.md` + `VERSION` folder ini terupdate.
- [ ] Tidak menyentuh `src/`/`include/`/`stdlib/`/`RUDY_VERSION`.
- [ ] `git status` bersih dari file sampah (`.tmp`, log raksasa di luar `logs/`).
