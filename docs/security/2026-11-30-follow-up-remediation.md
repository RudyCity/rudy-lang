# Remediasi Lanjutan — Temuan Sisa + SIGPIPE

**Tanggal:** 2026-11-30
**Basis:** `REMEDIATION-PLAN.md`, `docs/security/2026-11-27-p0-remediation.md`, `docs/security/2026-11-27-c2-triage.md`
**Sifat:** catatan implementasi (kode sudah di-commit). Bukan audit baru.

---

## 0. Ringkasan

P0 (enam temuan confirmed) dan sebagian besar C-2 sudah ditutup pada tranche 2026-11-27.
Tranche ini menutup **sisa follow-up** yang masih konkret, plus **satu temuan baru** yang
ditemukan saat menguji jalur error server.

| Commit | Isi |
|---|---|
| `04fbddf` | Temp file lewat handle eksklusif + semua tulis bytecode diperiksa |
| `39aada3` | Aritmetika parser model berbatas + writer temp lewat safe-open + perbaikan ONNX |
| `6c63e95` | Proyeksi LoRA dibatasi kapasitas buffer aktivasi model |
| `ac1bda6` | Pemuatan `llama`/`ggml`/`mtmd` hanya dari samping executable |
| `8fe79ff` | Header budget + 408 + tolak API key kosong + SIGPIPE |
| `8dda691` | Middleware web fail-closed, CSRF dibandingkan, identitas peer, CORS/bind |
| `676c32f` | RDYPKG1: cap per-entry/kumulatif + gagal keras saat ukuran wrap |
| `695cb6d` | Gate fixture parser, generator fixture, workflow CI ASan |
| `de91b7e` | Validasi path reservasi tidak bisa diblokir FIFO (`O_NONBLOCK`) |
| `a1ed43b` | Hapus helper `pbListHeader` yang tak terpakai (gate `-Werror`) |
| `165902f` | Dokumen remediasi lanjutan (file ini) |
| `…` | Gate regresi server (`tests/security/run_server_checks.sh`) di workflow |

---

## 1. Temuan baru: remote DoS lewat SIGPIPE

Server HTTP (`rudy serve` maupun `web.App().listen`) menulis respons dengan `send()`.
Pada POSIX, jika klien me-reset koneksi saat server menulis (`SO_LINGER{1,0}` lalu
`close`), kernel mengirim `SIGPIPE`; disposisi default **mematikan seluruh proses**.
Crash handler yang dipasang hanya menangani `SIGSEGV/SIGABRT/SIGFPE/SIGILL`.

Reproduksi (build ASan, app `web.App().listen(18098)` melayani body 200 KB):

```
server alive before: yes
connect failed on try 1: [Errno 111] Connection refused
SERVER_ALIVE_AFTER=no
```

Satu koneksi sudah cukup. Perbaikan: `signal(SIGPIPE, SIG_IGN)` di POSIX pada kedua
server, ditambah `MSG_NOSIGNAL` pada `send` (fallback `0` bila tidak tersedia).
Sesudah perbaikan: enam koneksi reset + request lanjutan → `SERVER_ALIVE_AFTER=yes`,
request lanjutan `200 OK`.

---

## 2. Hardening temp file

- `rudyReserveTempFile(Beside)()` mengembalikan `FILE*` hasil
  `O_CREAT|O_EXCL|O_NOFOLLOW` (0600); `repl.c` (payload tertanam) dan `main.c`
  (bundle standalone) menulis **lewat handle** yang sama, tidak pernah membuka ulang
  berdasarkan nama.
- `serializeChunk` memeriksa setiap `fwrite`/`fflush`/`fclose` dan menghapus output
  bila gagal; `serializeChunkToFile`/`deserializeChunkFromFile` ditambahkan.
- `rudyOpenReservedForWrite()` dipakai seluruh exporter (`ai_model_format`,
  `ai_gguf_converter`, `ai_mlx_converter`, `ai_rmdl_to_gguf/safetensors/mlx`):
  `O_NOFOLLOW` + `fstat` regular + `nlink == 1`, dengan fallback
  `ENOENT → O_CREAT|O_EXCL` agar output baru tetap bisa dibuat.
- Konsumen path reservasi (`ai_serving` bridge, `ai_model_cli` bridge,
  `ai_retrain_distill`) memverifikasi regular-file sebelum dipakai.
- `O_NONBLOCK` ditambahkan pada open-side validasi agar FIFO yang ditanam tidak
  memblokir proses.

Batasan yang tersisa: jendela reserve→reopen antar tahap konversi baru bisa ditutup
penuh dengan API yang menyerahkan `fd`/`FILE*` ke loader; hardlink hanya terdeteksi di
POSIX; side file JSON teks (MLX/index) belum memakai helper.

---

## 3. Parser model

| Area | Perubahan |
|---|---|
| GGUF | Tolak `tensor_count`/`block_count` di luar batas + aritmetika checked; tolak rank > 8 (dulu menghasilkan `.rmdl` yang ditolak loader); static assert 64-bit digerbangi |
| SafeTensors | Rank ≤ 8, produk shape == jumlah elemen, span `data_offsets` dibatasi ukuran file nyata |
| RMDL | Produk shape == `totalElements` (kedua loader), batas payload wrap-safe, panjang baca FP64 dari alokasi, byte-count payload checked |
| ONNX | Produk dims `rudy_ck_mul` + cap, pasangan `state_dict` nama→tensor diperbaiki (sebelumnya bobot Gemm/MatMul tidak pernah ter-attach), `source_path` diambil dari nilai path, bukan list `layers` |
| `.rasm` | `LAYER_COUNT` dibatasi kapasitas array |
| Inspeksi | `rudy model info` membatasi `metadataLen`/`layerCount` dan memeriksa hasil baca |

---

## 4. LoRA, serving, dan web

- **LoRA**: `rmdlLoraApplyBounded()` menerima kapasitas buffer pemanggil dan melewati
  proyeksi yang tidak muat (satu peringatan per proses); 10 call site mengirim kapasitas
  nyata, termasuk `qkv_proj`, `ssm_out`, dan gated attention yang sebelumnya lolos checker.
- **Serving**: autentikasi sebelum body, budget header 10 s + 408, API key kosong
  ditolak (CLI dan `openai.serve()`), rate limiter menghitung request yang ditolak,
  SIGPIPE diabaikan.
- **Web**: guard tanpa secret → 500/401 (bukan allow), CSRF membandingkan header vs
  cookie secara constant-time, `ip_filter` memakai IP peer (`X-Forwarded-For` hanya
  dengan `trust_proxy`), app ber-kredensial tidak lagi mengirim `ACAO: *`,
  `App().listen()` default loopback + mencetak alamat nyata, header request dan peer
  address sampai ke middleware.

---

## 5. Verifikasi

Dijalankan pada tree yang sudah di-commit saat tranche itu selesai (HEAD `a1ed43b`),
salinan bersih, Release + `-DRUDY_WERROR=ON` (gate CI). Hasil untuk HEAD terakhir
(`5b5b520`) ada di §6.1a.

| Cek | Hasil |
|---|---|
| Build `rudy` + `rudy_test` | **RC=0** (Werror bersih) |
| `tests/security/run_fixtures.sh` | **13/13 PASS** |
| `tests/security/run_server_checks.sh` | **14/14 PASS** (bind loopback, auth, CORS, XFF spoof, SIGPIPE, `--api-key ""`) |
| `tests/security/p0_regressions.rdy` | **ALL CHECKS PASSED** |
| Job CI "Linux (GCC)": build semua target + `rudy_test` + `rudy_test_threads` + `rudy_test_socket_posix` + `rudy_version_check` + smoke hello | **semua rc=0**, `rudy_test` **262 pass** |
| Job CI "portable runtime" (QuickJS OFF): build + hello + gate JS fail-closed (exit 70) + probe AVX2/scalar parity | **semua lulus** |

Catatan lingkungan: `rudy_test` memakai mock TCP server, jadi **loopback harus up** (`ip link set lo up`). Di runner CI selalu up; di sandbox uji lokal tanpa loopback, test DB berhenti dengan assertion — itu artefak environment, bukan regresi.

Verifikasi tambahan selama pengerjaan: konversi GGUF/SafeTensors/`rudy convert`
byte-identik, `rudy build` + executable hasil mencetak payload, `--dry-run` tidak
menjalankan init, 360 mutasi fixture parser tanpa crash, SIGPIPE before/after.

---

## 6. Status lanjutan dan sisa pekerjaan

### 6.1 Sudah dikerjakan setelah bagian 5

| Perubahan | Status |
|---|---|
| `rudyOpenReservedForText()` + side file JSON (MLX, SafeTensors index) | **commit `ffaf341`** |
| Sanitasi CR/LF pada metadata `;key=value` (cegah injeksi baris lewat `source_path`) | **commit `ffaf341`** |
| **Worker pool `rudy serve`** (4 worker + antrian 128, inferensi diserialkan mutex, 503 saat antrian penuh, 408/401/413 tetap) | **commit `5b5b520`** (menyatu dengan fitur `task-6`: stop sequence/seed/penalty yang belum di-commit saat pool mendarat) |
| Gate server diperluas: starvation slowloris, 2 request konkuren, reset mid-response, SIGINT + socket hilang | **commit `5b5b520`** |

Bukti pool (`tests/security/run_server_checks.sh`): **21/21 PASS** — slowloris tidak
lagi memblokir klien lain (**0,00 s**, sebelumnya **9,81 s**), dua request konkuren
selesai, reset mid-response tidak mematikan proses, SIGINT keluar dan socket listen
hilang. `run_fixtures.sh` tetap 13/13, `p0_regressions.rdy` ALL PASSED.

### 6.1a Verifikasi terakhir (HEAD `5b5b520`, salinan bersih)

| Cek | Hasil |
|---|---|
| Build Release `-DRUDY_WERROR=ON` (`rudy` + `rudy_test`) | **RC=0** |
| `run_fixtures.sh` | **13/13 PASS** |
| `run_server_checks.sh` | **21/21 PASS** |
| `rudy_test` (loopback up) | **264 pass, rc=0** |

### 6.2 Item yang ditutup pada putaran terakhir

| Item | Commit | Ringkasan |
|---|---|---|
| **CSRF ber-sesi** | `683ebb2` | `c.csrf_token()` mencetak token CSPRNG, menyimpannya di sesi (`csrf`), dan `csrf` middleware membandingkan header dengan token sesi secara constant-time (cookie pair tidak bisa menimpa); app tanpa sesi tetap memakai double-submit. Fixture `web_csrf_session.rdy` + p0 bagian [15]. |
| **`RUDY_LLAMA_DLL` absolut-only** | `ecbd2e8` | Predikat path absolut yang sama di engine, gate `--tiered` (`ai_gguf_cli.c`) dan gate Q8-KV (`ai_model_cli.c`). Nilai relatif/kosong → satu peringatan `[rudy/edge] ignoring RUDY_LLAMA_DLL=… (empty or not an absolute path)` dan dianggap unset; pencarian beside-executable tetap berjalan. Docs diperbarui. |
| **Sanitasi metadata `;`** | `2ed3d74` | Konverter GGUF/MLX kini menyaring `;`/CR/LF pada `source_gguf`, `teacher`, `architecture` sebelum ditulis; injeksi record metadata lewat path/arch tertutup. |
| **Overflow buffer metadata** (ditemukan saat verifikasi) | `2ed3d74` | Loop `extraMeta`/scalar menulis ke `metaBuf + metaLen` tanpa cek `metaLen < sizeof(metaBuf)`; metadata >4 KB meng-underflow argumen ukuran dan menulis melewati buffer stack 4096 byte (nilai 5000 byte membocorkan 983 byte stack ke file ekspor). Kini fail-closed + clamp panjang. |
| **Double free vocab** (ditemukan saat verifikasi) | `5d61cdc` | `resolveCompanionGgufPath()` membebaskan `mbuf`/`fclose` di cabang `source_gguf` lalu membebaskan lagi di cleanup saat GGUF sumber hilang → model hasil konversi gagal dimuat dengan `free(): double free detected`. Kini satu cleanup. |

Verifikasi putaran ini (salinan bersih HEAD + patch, Release `-DRYD_WERROR=ON`):
build **RC=0**, fixture gate **13/13**, server gate **21/21**, p0 driver (15 bagian)
**ALL CHECKS PASSED**, fixture CSRF sesi **OK**, unit suite **264 pass rc=0**.

### 6.3 Sisa pekerjaan (analisis, bukan bug terbuka)

1. **Serah-terima `fd` ke loader/konverter** — **dianalisis, tidak diperlukan**:
   helper safe-open sudah menolak symlink, hardlink (`nlink != 1`), FIFO, dan
   non-regular file. Varian yang tersisa (penggantian dengan file regular milik
   penyerang di direktori output) hanya memberi penyerang kemampuan yang sudah ia
   miliki atas direktori itu, dan tidak bisa mengarah ke file korban karena hardlink
   ditolak. Refactor `fd` lintas modul tidak menambah jaminan keamanan.
2. **Hardlink di Windows** — `_stat` tidak punya padanan link count; hanya reparse
   point/direktori yang ditolak. Batasan platform, bukan regresi.
3. **Escaping `=` di metadata** — `;`/CR/LF sudah diganti spasi (lossy, hanya
   provenance). Meng-escape `=` memerlukan perubahan format + reader dan tidak
   menambah jaminan: `=` di dalam value tidak memulai record baru.
4. **Token CSRF berotasi** — setiap `c.csrf_token()` menimpa `session["csrf"]`;
   bila ingin token stabil per sesi, ganti menjadi "kembalikan token yang sudah
   ada" (satu baris).
