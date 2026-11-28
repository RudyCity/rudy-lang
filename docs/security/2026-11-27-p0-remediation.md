# Remediasi P0 — Parser & Serving (Workstream A)

**Tanggal:** 2026-11-27
**Basis:** `REMEDIATION-PLAN.md` (audit `rudy-lang-run-1`, source ref `6d87040`)
**Ruang lingkup commit ini:** Workstream A (FIX-01 … FIX-06) + helper B-1 + pengerasan VAL-03 + fixture/gate regresi.

---

## 1. Ringkasan perubahan

| ID | Berkas | Perubahan |
|---|---|---|
| FIX-01 | `src/ai/ai_gguf_converter.c` | `tensor_count` divalidasi terhadap ukuran file nyata, cap 10.000.000, dan `SIZE_MAX` **sebelum** `calloc`. Tabel tensor dialokasikan dengan `calloc` dan loop dibatasi `tensorCapacity`, bukan nilai mentah header. |
| FIX-02 | `src/ai/ai_gguf_converter.c` | `block_count` ditolak bila `> 4096` atau mendekati `UINT32_MAX`, sehingga `block_count + 2` tidak pernah wrap. `totalRmdlLayers` jadi `const` dan loop penulis dibatasi padanya. |
| FIX-03 | `src/ai/ai_serving.c` | Prompt assembler berhenti ketika `outOffset + 1 >= maxPromptLen`, dan panjang hasil `snprintf` di-clamp ke `maxPromptLen - outOffset - 1`. `contentBuf`/`objStr` tetap dibebaskan pada jalur berhenti. |
| FIX-04 | `src/ai/nn_extra.c` | Rank SafeTensors > 8 ditolak; produk shape, jumlah elemen, dan `data_offsets` harus konsisten sebelum tensor dialokasikan. Berkas ditolak dengan pesan jelas, bukan tensor rusak. |
| FIX-05 | `src/tooling/cli.c`, `src/tooling/cli_init.c` | `--dry-run` tidak lagi memanggil `runDefaultInitScript()`; penjaga kedua ditambahkan di dalam loader init. |
| FIX-06 | `src/ai/ai_serving.c` | Posisi akhir header disimpan sebagai **offset** (`hdrEndOff`), bukan pointer. Auth gate menurunkan pointer dari `rxBuf` saat ini (setelah `realloc`) dan men-NUL-kan terminator hanya selama pemindaian kredensial. |
| VAL-03 | `src/ai/gguf_dequant.c`, `include/rudy/ai/gguf_dequant.h`, `src/ai/ai_gguf_converter.c` | `ggufTypeBytesChecked()` mendeteksi wrap aritmetika blok. Converter memakainya, memeriksa `offset + payload <= file size`, dan menghapus output parsial bila satu tensor ditolak. |
| B-1 | `include/rudy/core/safe_arith.h` | Helper `rudy_ck_add`, `rudy_ck_mul`, `rudy_ck_mul_u64`, `rudy_count_ok`, `rudy_ck_calloc` + aturan pemakaian. |
| — | `src/ai/ai_gguf_converter.c` | `static_assert` untuk `sizeof(GgufInternalTensor) == 232` dan `sizeof(GgufSerializedLayer) == 120`. |
| — | `src/ai/ai_serving.c`, `include/rudy/ai/ai_serving.h` | Test seam `rudyTestExtractChatMLPrompt()` agar FIX-03 bisa diuji tanpa server + model. |

Sifat perubahan: hanya validasi/pertahanan. Format GGUF/RMDL/SafeTensors tidak berubah; input valid menghasilkan output yang sama (diverifikasi oleh kontrol positif di suite regresi).

Satu konsekuensi yang disengaja: tensor SafeTensors dengan `dtype` di luar `F32`/`F64`/`F16`/`BF16` yang lebarnya bukan 4 byte (mis. `I8`, `U8`, `BOOL`) kini **ditolak**. Loader memang selalu membacanya sebagai `int32` (4 byte per elemen), sehingga file seperti itu sebelumnya dibaca melebihi batas payload-nya; `U32`/`I32` dan dtype selebar 4 byte tetap diterima, dan round-trip `F16`/`BF16`/`U32` sudah diuji ulang.

## 2. Bukti verifikasi

Semua item di bawah dijalankan pada build `Release`, Windows x64:

```
build-sec/Release/rudy.exe tests/security/p0_regressions.rdy
  -> 37 checks, ALL PASSED
```

| Temuan | Fixture | Hasil |
|---|---|---|
| FIX-01 | `bad_tensorcount.gguf` | ditolak: `implausible GGUF header … tensor_count=9223372036854775808`; exit ≠ 0; tidak ada `.rmdl` tersisa. |
| FIX-02 | `bad_blockcount.gguf` | ditolak: `implausible block_count 4294967295 … (max 4096)`; kontrol `block_count=1` menghasilkan `layerCount = 3`. |
| VAL-03 | `gguf_typebytes.gguf`, `gguf_short_payload.gguf` | ditolak: `unconvertible payload (2^62 elemen)` dan `payload runs past end of …`. |
| FIX-04 | `t_9dim.safetensors` | ditolak: `rank=9 … Refusing malformed SafeTensors file`. |
| FIX-05 | `dryrun/` | `--dry-run` → hanya `Syntax OK`, marker init tidak muncul; run normal tetap mengeksekusi init dan skrip. |
| kontrol | `valid_tiny.gguf`, `t_valid_8d.safetensors` | konversi/pemuatan tetap sukses; header RMDL `layerCount = 3`. |

Uji unit baru (tanpa model, tanpa socket):

```
build-sec/Release/rudy_test testSecurityP0SafeArith      -> PASSED
build-sec/Release/rudy_test testSecurityP0ServingPrompt  -> PASSED
```

`testSecurityP0ServingPrompt` memakai payload audit (4 pesan 65500/65500/20/5 byte) pada buffer 131.072 byte dan memastikan prompt tetap NUL-terminated di dalam buffer, plus kontrol bahwa ChatML normal tidak berubah.

Verifikasi jalur remote (server nyata, `rudy serve test_react_model.rmdl --api-key …`):

| Skenario | Hasil |
|---|---|
| body 600.043 byte + Bearer salah | `401`, server tetap melayani request berikutnya (FIX-06) |
| 4 pesan total 131.161 byte + Bearer benar | `200`, tanpa crash (FIX-03) |
| Bearer benar, pesan pendek | `200` (kontrol) |

## 3. Gate CI

`.github/workflows/ci.yml`, job **ASan + UBSan**, dua step baru:

1. `Run security P0 unit suites under ASan` — menjalankan kedua suite baru dengan `detect_leaks=1`.
2. `Run security P0 container fixtures under ASan` — menjalankan driver regresi dengan `RUDY_BIN=build-asan/rudy`; kegagalan mematikan job.

Checklist review di `CONTRIBUTING.md` diperluas dengan butir "Untrusted-length checklist".

## 4. Tranche lanjutan — dua item needs-validation (VAL-01, VAL-02)

Dikerjakan pada hari yang sama setelah commit P0 `07261e8`, sebagai tranche terpisah.

| ID | Berkas | Perubahan |
|---|---|---|
| VAL-02 | `src/ai/ai_model_format.c` | Helper `rmdlTensorShapeConsistent()` (rank ≤ 8, setiap dim > 0, produk shape tidak overflow, produk == `totalElements`) dipakai oleh **kedua** loader (stream dan mmap) sebelum tensor dialokasikan. |
| VAL-01 | `src/tooling/pkg_registry.c` | Ukuran entri RDYPKG1 dibandingkan dengan sisa byte (`sz > artLen - off`), bukan `off + sz` yang bisa wrap; `unpacked != fcount` kini memfailkan instalasi. |

**Mengapa VAL-02 berbahaya:** pada jalur stream FP64, tensor dialokasikan dari produk shape lalu `fread()` membaca `totalElements` double **sesuai nilai deklarasi file** — model dengan shape `[1]` dan 4.096 elemen menulis 32 KB ke buffer 8 byte (heap overflow). Sebaliknya, deklarasi lebih kecil dari produk shape membuat dequantizer membaca melewati payload. Kedua arah kini ditolak.

**Bukti:**

```
rudy -c "import torch; torch.load_model('tests/fixtures/security/rmdl_shape_mismatch.rmdl')"
  -> RuntimeError: Tensor 'w' in mmap model '…' has a shape that does not match its
     declared element count - refusing the file.   (exit 70)
rudy -c "import torch; torch.load_model('tests/fixtures/security/rmdl_valid_fp64.rmdl')"
  -> RMDL_LOADED (exit 0)
```

```
RUDY_REGISTRY=tests/fixtures/security/rpkg_registry rudy pkg add evil
  -> [RUDY PKG] Error: corrupt or unsafe entry 'a' in artifact - aborting unpack. (exit 1)
RUDY_REGISTRY=tests/fixtures/security/rpkg_registry rudy pkg add good
  -> [OK] Installed good@1.0.0 … (exit 0)
```

Model RMDL yang sudah ada di repo (`test_react_model.rmdl`, `test_autoheal_tmp.rmdl`) tetap termuat. Driver regresi kini menjalankan **40 check** (sebelumnya 27).

## 5. Tranche B-3 — pipeline `rudy serve`

**Masalah:** `runAiHttpServer()` membaca body (hingga 16 MiB) **sebelum** autentikasi, sehingga klien tanpa kredensial bisa memaksa alokasi dan I/O pada server ber-`--api-key`. Rate limit juga hanya menghitung request yang lolos auth, sehingga probing 401 gratis. `--api-key ""` (atau flag tanpa nilai) mematikan autentikasi secara senyap.

**Perubahan (`src/ai/ai_serving.c`):**

1. Urutan baru: baca header → rate limit → preflight OPTIONS → auth → **baru** baca body → routing.
2. Rate limiter dipindah ke depan dan mencatat **setiap** request (termasuk 401/413/429); ia memakai rolling window yang sama.
3. `Content-Length` dicari dengan `serveFindInHeader()` yang dibatasi pada rentang header, sehingga body JSON tidak bisa menyelundupkan baris header.
4. Pointer body diturunkan dari `hdrEndOff` setelah body selesai dibaca (aman terhadap `realloc`).
5. `--api-key` kosong/blank/ tanpa nilai → exit 1 dengan pesan jelas.

**Bukti (server nyata, `rudy serve test_react_model.rmdl --api-key secret`):**

| Permintaan | Sebelum | Sesudah |
|---|---|---|
| Bearer salah + `Content-Length: 20000000` | 413 (body diproses lebih dulu) | **401** |
| Bearer salah + body terpotong (`Content-Length: 100`, kirim 7 byte) | 400 | **401** |
| Bearer benar + `Content-Length: 20000000` | 413 | **413** (batas tetap berlaku) |
| Bearer benar + body normal | 200 | **200** |
| `--rate-limit 3`, 5 request ber-Bearer salah | 5×401 | **3×401 lalu 2×429** |
| `--api-key ""` / `--api-key` tanpa nilai | server jalan tanpa auth | **exit 1 + pesan** |

## 6. Tranche B-6 — urutan pencarian DLL/native library

**Masalah:** library opsional (`llama.dll`, `ggml.dll`, `rudy_cuda.dll`, `onnxruntime`, `nvml.dll`, `nvcuda.dll`, plugin Flutter) dimuat dengan nama polos atau path relatif; `llama_engine.c` bahkan memanggil `SetDllDirectoryA()` dengan direktori relatif terhadap CWD. Siapa pun yang bisa menulis ke direktori kerja dapat menentukan biner yang dieksekusi proses.

**Perubahan:**

| Berkas | Perubahan |
|---|---|
| `include/rudy/core/dynlib.h`, `src/core/dynlib.c` (baru) | `rudyExecutableDir()`, `rudyLoadLibrarySafe()`, `rudyLoadLibraryBesideExecutable()`. Nama polos → hanya direktori OS (`LOAD_LIBRARY_SEARCH_SYSTEM32`); path → dijadikan absolut lalu `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR｜LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` (dependency di samping library, bukan CWD). Tanpa fallback yang mencari CWD. |
| `llama_driver_internal.h`, `llama_engine.c` | `LOAD_LIB` memakai loader aman; `SetDllDirectoryA()` dihapus; kandidat pertama adalah `llama.dll` di samping `rudy.exe`; direktori llama tetap dicatat untuk `ggml.dll`. |
| `ai_rmdl_gemv.c`, `cuda_autograd.c`, `builtin_stdlib_quant.c` | `rudy_cuda.dll`/`librudy_cuda.so` hanya dari samping executable (atau `RUDY_CUDA_LIB`/`%LOCALAPPDATA%`, keduanya dijadikan absolut); `dlopen("./librudy_cuda.so")` dan `LoadLibraryA("build\\Release\\...")` dihapus. |
| `onnx_engine.c` | `ORT_LOAD` memakai loader aman + percobaan di samping executable. |
| `ai_gguf_cli.c` (`nvml.dll`), `cuda_bridge.c` (`nvcuda.dll`) | Hanya System32. |
| `tooling/flutter_engine.c` | `"./flutter_engine.dll"` dihapus; samping executable lebih dulu. |

**Bukti:**

```
rudy_test testSecurityP0DynamicLoading
  [PASS] native module loading ignores the working directory
```

Suite tersebut menyalin DLL sah ke `rudy_cwd_probe.dll` di direktori kerja lalu memuatnya dengan nama polos: hasilnya **NULL**. Dengan `LoadLibraryA()` lama (urutan pencarian menyertakan CWD), file itu akan termuat. Regresi lain tetap hijau: `examples/01_hello.rdy`, `rudy model info test_react_model.rmdl`, driver 40 check, dan seluruh suite P0.

## 7. Tranche B-4 — temp file aman

**Masalah:** path sementara dibentuk dengan `snprintf("%s.tmp_%u_%u", path, clock(), rand())` lalu dibuka `fopen("wb")`. Nama dapat diprediksi dan `fopen` mengikuti symlink, sehingga direktori kerja yang bisa ditulis dapat mengalihkan penulisan; `repl.c` dan `main.c` bahkan memakai nama tetap (`_app_payload.tmp`, `_bundle_temp.rdyc`).

**Perubahan:**

| Berkas | Perubahan |
|---|---|
| `include/rudy/core/tempfile.h`, `src/core/tempfile.c` (baru) | `rudyReserveTempPath()` membuat nama unik dengan `O_CREAT｜O_EXCL` (plus `O_NOFOLLOW` dan mode 0600 di POSIX), mencoba ulang 64 nama; `rudyReserveTempPathBeside()` menurunkan direktori/prefix dari path target (file atau direktori). |
| `src/tooling/repl.c` | `_app_payload.tmp` tetap → reservasi eksklusif; gagal → payload tidak dijalankan. |
| `src/tooling/main.c` | `_bundle_temp.rdyc` tetap → reservasi eksklusif + cleanup saat gagal. |
| `src/ai/ai_model_format.c` | 7 situs `tmp_exp`/`tmp_st`/`tmp_gguf`/`tmp_mlx` memakai reservasi di samping target; gagal → ekspor ditolak (atau jalur konversi dilewati). |
| `src/ai/ai_serving.c` | bridge ephemeral `serve_tmp` (RMDL/GGUF) direservasi eksklusif; gagal → server berhenti dengan pesan jelas. |

**Bukti:**

```
rudy_test testSecurityP0TempFiles
  [PASS] temp files are created exclusively with unique names
torch.export_model(test_react_model.rmdl, 'exp_test.safetensors') -> True
torch.export_model(test_react_model.rmdl, 'exp_test.gguf')        -> True
```

Suite memverifikasi file benar-benar terbentuk, dapat ditulis/dibaca, dua reservasi tidak pernah memakai nama yang sama, dan bentuk "beside target" mempertahankan prefix target. Tidak ada file `.tmp_*` tersisa setelah ekspor; driver 40 check dan seluruh suite P0 tetap hijau.

## 8. Tranche B-5 — guard web fail-closed (auth, CSRF, ip_filter)

### 8a. Auth & CSRF

**Masalah:** guard `web.bearer_auth()`, `web.basic_auth()`, dan `web.jwt_auth()` hanya aktif bila secret/credential diisi; tanpa argumen guard **tidak melakukan apa pun** sehingga route "terlindungi" tetap terbuka. `web.csrf()` hanya memeriksa bahwa header `X-CSRF-Token` ada dan tidak kosong — nilai apa pun diterima. Token CSRF dibuat dari LCG ber-seed `time(NULL)` sehingga dapat diprediksi.

**Perubahan (`src/web/web_handlers.c`, `src/web/web_features.c`):**

1. `bearer_auth` tanpa token, `basic_auth` tanpa username/password, dan `jwt_auth` dengan secret kosong → **500** ("Server misconfigured …") dan request **ditolak**; bukan lagi lolos diam-diam.
2. Perbandingan token bearer memakai `timing_safe_compare()` (bukan `strcmp`), sehingga tidak bisa ditebak byte-per-byte.
3. `csrf` kini **double-submit**: nilai header `X-CSRF-Token` harus sama (constant-time) dengan cookie `csrf_token` yang diterbitkan server. Header saja, atau tanpa cookie, ditolak 403.
4. `web.csrf_token()` memakai CSPRNG OS (`BCryptGenRandom` / `/dev/urandom`), 128-bit entropy, tetap 32 karakter hex; bila tidak ada sumber acak aman → error, bukan token yang bisa ditebak.

**Bukti** (`tests/fixtures/security/web_auth_guard.rdy`, dijalankan driver check [9]):

```
  [ok] bearer_auth() without token denies        (500, body tidak bocor)
  [ok] bearer_auth enforces 401/200
  [ok] basic_auth() without credentials denies   (500)
  [ok] jwt_auth('') denies                       (500)
  [ok] csrf enforces the double-submit pair      (tanpa token 403; header saja 403;
                                                  pasangan cocok 200; tidak cocok 403)
  [ok] csrf_token() is 32 hex chars and unique
WEB_GUARD_OK
```

Suite web yang sudah ada (`testEnterpriseWebGuardsSuite`, `testAdvancedWebFrameworkSuite`) tetap lulus, dan driver regresi kini **42 check**.

### 8b. ip_filter dari IP peer, plus plumbing header/IP ke router

**Masalah:** `ip_filter` mengambil alamat dari `CF-Connecting-IP`/`X-Forwarded-For`/`X-Real-IP` (dikendalikan klien) dan default `127.0.0.1`. Lebih buruk, server HTTP live tidak meneruskan **header apa pun** ke router (`HttpRequest` hanya punya method/path/query/body), sehingga seluruh middleware auth/CSRF/ip_filter di jalur jaringan tidak pernah melihat `Authorization`, `Cookie`, atau alamat klien.

**Perubahan:**

| Berkas | Perubahan |
|---|---|
| `include/rudy/web/http_server.h` | `HttpRequest` mendapat `clientIp[64]` dan blok header mentah `headers[4096]`. |
| `src/web/http_server.c` | `handleClientPooled()` mengisi `clientIp` dari `getpeername()` sekali per koneksi dan menyalin blok header; `processClientRequest()` mem-parse header menjadi dict (nama dikanonikalisasi Title-Case, nilai di-trim, kemunculan pertama menang) dan mengisi `reqDict["headers"]` + `reqDict["remote_addr"]`. |
| `src/web/web_framework.c` | `app.fetch`/`app.handle` menerima `client_ip`/`remote_addr` dari pemanggil dan meneruskannya sebagai `remote_addr`. |
| `src/web/web_handlers.c` | `ip_filter` memakai `req["remote_addr"]`; header forwarded hanya dibaca bila `trust_proxy: true` (dan hanya hop pertama `X-Forwarded-For`). Tanpa alamat tepercaya + ada allow-list → **403 fail closed**. `web.ip_filter({...})` menyalin opsi `trust_proxy`. |

**Bukti:**

```
# In-process (driver check [11], fixture ip_filter_guard.rdy)
  [ok] peer address is authoritative
  [ok] forwarded headers are ignored by default
  [ok] unknown peer fails closed
  [ok] trust_proxy honours the first forwarded hop
IP_FILTER_OK

# Server HTTP nyata (web.App().listen, allow hanya 127.0.0.1)
GET /p                               -> 200 OK        (peer asli, bukan default hardcoded)

# Server HTTP nyata dengan bearer_auth('tok123')
GET /secure                          -> 401
GET /secure (Authorization: Bearer tok123)            -> 200
GET /secure (Authorization: Bearer nope)              -> 401
GET /secure (header huruf kecil "authorization")      -> 200

# Server HTTP nyata dengan web.csrf()
POST /post (tanpa token)                     -> 403
POST /post (header saja)                     -> 403
POST /post (cookie saja)                     -> 403
POST /post (cookie+header cocok)             -> 200
POST /post (cookie+header tidak cocok)       -> 403
```

Driver kini **53 check**; `testEnterpriseWebGuardsSuite`, `testAdvancedWebFrameworkSuite`, dan `testEnterpriseSecurityAndJWT` tetap lulus.

**Sisa B-5:** tidak ada (lihat 8c).

### 8c. CORS allowlist & `--bind`

- `web.cors({'origins': [...]})` (atau `web.cors([...])`) mengaktifkan allowlist: hanya `Origin` yang cocok yang digemakan ke `Access-Control-Allow-Origin` (+ `Vary: Origin`); origin lain tidak menerima header CORS sama sekali. Tanpa allowlist, wildcard `*` tetap dipertahankan agar kompatibel.
- Framework tidak lagi menimpa hasil keputusan middleware dengan `*`: lima titik injeksi CORS memakai `applyCorsOrigin()` yang membaca keputusan `cors_allow_origin` dari konteks (termasuk preflight `OPTIONS`).
- `rudy serve` menerima `--bind <addr>` sebagai alias `--host` (default tetap loopback `127.0.0.1`); banner mencetak alamat bind yang sebenarnya.

**Bukti** (fixture `tests/fixtures/security/web_cors_guard.rdy`, driver check [12]):

```
  [ok] allowed origin is echoed
  [ok] disallowed origin gets no CORS header
  [ok] default cors still serves the wildcard
CORS_OK
```

Dan server nyata: `rudy serve test_react_model.rmdl --bind 127.0.0.1 --port 18127 --api-key k` → `GET /health` (Bearer k) `200`.

## 9. Tranche B-7 — init script & isolasi import

**Masalah:** (a) init script yang dieksekusi tidak pernah dilaporkan, sehingga operator tidak tahu file mana yang berjalan saat startup; (b) `vmGetOrLoadModule()` mengeksekusi file dari direktori kerja **ke dalam modul yang sudah ada**, termasuk modul built-in — `import os` dengan `./os.rdy` akan menjalankan kode lokal di dalam namespace `os`; (c) `-I` tidak memengaruhi resolusi modul sama sekali (hanya membuang `RUDYPATH`/`PYTHONPATH`).

**Perubahan:**

| Berkas | Perubahan |
|---|---|
| `src/stdlib/builtin.c` | `getOrCreateModule()` menandai modul yang dimiliki built-in dengan `__builtin_module__ = true`. |
| `src/runtime/vm_ops_import.c` | Modul bertanda built-in langsung dikembalikan; file dari CWD tidak lagi dieksekusi ke dalamnya. `-I` menambah flag `s_isolatedImports` yang membuat resolver melewati direktori kerja dan direktori skrip. |
| `src/tooling/cli.c` | `setupSysModule()` memanggil `vmSetIsolatedImports(opts->isolated)` dan tidak menambahkan entri `""` (CWD) ke `sys.path` saat `-I`. |
| `src/tooling/cli_init.c` | Mencetak `[rudy] init script: <path>` ke stderr saat init benar-benar dijalankan. |

**Bukti** (`tests/fixtures/security/shadow/`, driver check [10]):

| Perintah (cwd = `shadow/`) | Hasil |
|---|---|
| `rudy probe.rdy` (`import json`, ada `./json.rdy` berisi marker) | `PROBE_DONE`; marker shadow **tidak** muncul |
| `rudy -I probe.rdy` | `PROBE_DONE`; marker shadow tidak muncul |
| `rudy probe_local.rdy` (`import mylib`) | `MYLIB_LOADED` |
| `rudy -I probe_local.rdy` | exit 70 `No module named 'mylib'`; `MYLIB_LOADED` tidak muncul |
| `cd dryrun && rudy ok.rdy` | stderr memuat `[rudy] init script: rudy.config.rdy` |
| `cd dryrun && rudy --dry-run ok.rdy` | tidak ada baris init |

Suite terkait tetap hijau: `testStandardModules`, `testCliInitRuntimeSuite`, `testMustHaveEcosystemSuite`, `testPkgManagerExtended`, `testFromImport`. Driver kini **51 check**.

**Sisa B-7:** `./rudy.config.rdy` masih berjalan secara default. Perubahan ke opt-in penuh adalah **breaking change** (menurut kebijakan semver repo butuh MAJOR), jadi tranche ini menambahkan kontrol eksplisit tanpa memutus setup yang ada: flag `--no-config-init` dan environment `RUDY_NO_CONFIG_INIT` melewati **hanya** file konfigurasi direktori kerja (`$RUDY_INIT` dan init per-user tetap berjalan), dan path init selalu dicetak. Bukti tambahan di driver: `rudy --no-config-init ok.rdy` dan `RUDY_NO_CONFIG_INIT=1 rudy ok.rdy` tidak menjalankan `rudy.config.rdy`, tetapi skrip pengguna tetap berjalan.

## 10. Tranche B-2 — bounded reader untuk parser yang tersisa

Dikerjakan paralel oleh tim (satu agen per kelompok file, scope file disjoint), lalu diintegrasikan dan diuji terpusat.

| Berkas | Perubahan |
|---|---|
| `src/ai/ai_rmdl_lora.c` | Helper bounded-reader (`loraStreamSize`, `loraSkip`, `loraMatrixShape`, `loraParseLayerIndex`, …). Indeks layer dari nama tensor divalidasi `0 ≤ idx < n_layers` dan `< 64` di kelima jalur parse (sebelumnya `sscanf` + tanpa cek `lIdx < 0` → `layers[-1]`). `loadLoraBinary` menolak `n_layers` di luar 1..64 dan rank di luar 1..4096; `loadProjBin` memvalidasi `in_dim/out_dim/rank` dan byte payload ≤ sisa file sebelum `calloc`/`fread`; `loadLoraGguf` membatasi `n_tensors` (`rudy_count_ok` + `rudy_ck_calloc`), menolak `ndims > 8`, memvalidasi bentuk A/B per peran dan offset payload; importer PEFT memakai `strtol/strtod` + batas, dan mewajibkan `data_offsets == elements × dtype size` di dalam file. |
| `src/ai/ai_rmdl_vocab.c` | Cap token/merge ≤ 16 juta di keempat reader, `vocabHashCapacity()` overflow-safe (menggantikan loop yang bisa berputar saat `count*2` wrap), semua alokasi dicek, panjang string token ≤ 65535 (batas format `.rmdl`), offset vocab dihitung dengan `rudy_ck_add`, dan setiap jalur tolak menutup `FILE*`. |
| `src/ai/onnx_import.c` | Produk dims lewat `rudy_ck_mul` sebelum `newTensor`, rank > 8 ditolak, payload divalidasi terhadap shape **sebelum** alokasi (`rudy_count_ok`), jumlah node+initializer dibatasi `min(graphBytes/2+1, 1e6)`, dua alokasi staging LoRA memakai `rudy_ck_mul`. |
| `src/ai/ai_mlx_converter.c`, `src/ai/ai_mlx_dequant.c` | Header safetensors dibatasi ke ukuran shard, wajib punya `shape`+`data_offsets`, menolak produk overflow/offset negatif/`dataEnd` melewati payload, dan mewajibkan `elements × dtypeSize == payloadBytes`. Group-count dihitung 64-bit; `ceil(inFeatures/gSize) <= scalesCols` ditegakkan; buffer baris (`rowFp32`, `rowWork`, `wRow`) dialokasikan dari `cols` tervalidasi dengan `rudy_ck_mul`; layer index < 4096. Temp path prediktabel diganti `rudyReserveTempPathBeside()`. |
| `src/ai/ai_model_asm.c` | `LAYER_COUNT` wajib 1..128; dims per-layer negatif/`>131072` ditolak; tensor parameter yang melebihi 131072 elemen kini **ditolak** (sebelumnya dipotong diam-diam); `flushCurrentTensor` mengembalikan status. |
| `src/ai/ai_model_cli.c` | `metadataLen + 1` overflow-safe + harus didukung ukuran file nyata; tabel layer ikut dibatasi; `printf("%-14s")` pada nama 64 byte → `%-14.*s`; temp bridge → `rudyReserveTempPathBeside()`. |
| `src/ai/ai_gguf_converter.c` | Produk elemen tensor (`elems *= dims[d]`, termasuk loop dim > 8) di-cek `rudy_ck_mul_u64`; overflow → tensor/file ditolak, bukan dibungkus. |
| `src/ai/ai_retrain_distill.c` | Temp teacher baseline `build/_teacher_tmp_<pid>.rmdl` → reservasi eksklusif. |

### Dua cacat yang ditemukan saat verifikasi tranche ini

1. **Use-after-free di jalur diagnostik VAL-02** (ditemukan oleh harness `fuzz/rmdl_load_fuzzer`): `rmdlLoadModelMmap()`/`rmdlLoadModel()` membebaskan `sTensors` lalu memformat pesan dengan `sTensors[t].name`. Nama disalin ke buffer lokal sebelum free (kedua loader). Ini bug pada commit `271155c` — diperbaiki di tranche ini.
2. **LoRA geometry tidak dicek terhadap model** (triage C-2 unit 1.1): `rmdlLoraApply()` hanya tahu ukuran proyeksinya sendiri, sementara engine menulis ke `q_buf`/`k_buf`/`v_buf`/`attn_out_buf` yang dialokasikan dari geometri model. Adapter `.lora` dengan `out_dim` besar menulis melewati buffer. `rmdlTransformerAttachLora()` kini memvalidasi semua proyeksi terhadap `dim/q_dim/kv_dim/intermediate_dim` dan menolak adapter dengan pesan jelas (adapter dibebaskan, model tetap berjalan tanpa LoRA).
3. **RBAC redefinition** (triage 9.1): `rbac.define_role()` pada role yang sudah ada tidak me-reset `permCount`, sehingga definisi kedua menulis `perms[32]` (OOB). Kini `permCount` di-reset dan penulisan dibatasi `MAX_PERMS_PER_ROLE`, dengan peringatan bila daftar dipotong.

**Bukti:** build bersih (`rudy` + `rudy_test`), driver keamanan **56 check hijau**, dan suite terkait lulus: `testOnnxEngineSubsystem`, `testGGUFInferenceEngine`, `testModelExportAndInferenceSuite`, `testLoraResidualAndQ3BlockSuite`, `testQwenLoRAIntegration`, `testAiRmdlMmapSuite`, `testRmdlNoExecSuite`, `testModelCompressionSuite`, `testAiTopicIndexSuite`, `testGgufDendriticSuite`, `testAiRsiFrameworkSuite`, `testEnterpriseSecurityAndJWT`.

## 11. Tranche C-3 / D — workflow rilis & fuzz target

**Release workflow** (`.github/workflows/release.yml`): `contents: write` hanya pada job publish (workflow-level `contents: read`); tidak ada ekspresi `${{ }}` di dalam `run:` (semua via `env:` + variabel ter-quote), plus validasi bentuk tag sebelum mencapai `gh release` (mencegah argument injection); unduhan git-cliff memakai sha256 ter-pin sebelum ekstraksi (bukan `curl | tar`); artifact diunduh per nama/platform dan penggabungan nama yang bentrok kini error keras; `SHA256SUMS.txt` tetap mengecualikan dirinya dan diverifikasi.

**Version-bump workflow** (`.github/workflows/version-bump.yml`): masalah yang sama diperbaiki (interpolasi langsung ke `sed`, `curl | tar`), ditambah penolakan versi non-semver sebelum `sed`.

**Fuzz target** (`fuzz/`): empat harness baru — `gguf_parse_fuzzer`, `rmdl_load_fuzzer`, `lora_load_fuzzer`, `onnx_import_fuzzer` — memakai temp file eksklusif (`fuzz/fuzz_tempfile.h`) dan VM per proses (`fuzz/fuzz_vm.h`), dengan korpus seed dari `tests/fixtures/security/` (di-commit lewat negasi `.gitignore`). `fuzz/build.sh` diperbaiki (include ONNX Runtime, konflik `quickjs_disabled.c`) dan kini membangun kelima target; job CI `Fuzz` menjalankan keempat parser masing-masing 60 detik.

## 12. Tranche C-2 — triage 10 unit blocked

`docs/security/2026-11-27-c2-triage.md` memuat triage 24 kandidat dari 10 unit blocked: **6 valid**, **15 sudah termitigasi** (12 di antaranya baru tertutup oleh tranche B-2 di atas), **3 ditolak**, 0 butuh bukti runtime. Kandidat P1 (LoRA geometry) dan P2 (RBAC) sudah dipatch pada tranche ini; sisanya tercantum dengan lokasi patch + fixture yang dibutuhkan.

## 13. Status akhir & yang belum dikerjakan (Workstream B–D)

Seluruh Workstream A (FIX-01…06), tiga item needs-validation (VAL-01/02/03), kelima item Workstream B yang berdampak tinggi (B-3, B-4, B-5, B-6, B-7), **B-2**, **C-3 (workflow rilis)** dan **D (fuzz target)** sudah dikerjakan, diuji, didokumentasikan, dan di-commit. Yang tersisa:

- **B-3 sisa (opsional)**: worker/antrian agar satu koneksi tidak memonopoli handler.
- **B-7 sisa**: keputusan MAJOR untuk menjadikan `./rudy.config.rdy` opt-in secara default; kontrol `--no-config-init`/`RUDY_NO_CONFIG_INIT` sudah tersedia (§9).
- **C-2 tersisa**: satu kandidat saja — **7.2** (satu koneksi memonopoli satu handler di `ai_serving.c`), yang merupakan perubahan desain (worker/antrian) dan sudah ditandai opsional. Kandidat 9.2 (`maskSensitiveData`), 10.1 (DAP UAF) dan 10.2 (LSP `Content-Length`) sudah ditambal dan diverifikasi; 1.5 (slot PEFT duplikat) tertutup oleh tranche B-2. Rincian ada di addendum §14 `docs/security/2026-11-27-c2-triage.md`.
- **Hardening lanjutan yang tercatat** (bukan temuan valid): action GitHub dipin ke SHA, toolchain rilis reproducible, build provenance, signature git-cliff, serta `ai_gguf_converter.c:521` `strlen(vocab->id_to_token[i])` tanpa cek NULL.

**Ringkasan commit remediasi:** `07261e8` (P0), `271155c` (VAL), `f7b8761` (B-3), `ba8b4b7` (B-6), `fa1a6e5` (B-4), `4c14ff8` (B-5 auth/CSRF), `cca353a` (B-7), `dc4da5c` (B-5 ip_filter + header plumbing), `af16cea` (B-5 CORS/--bind), `311b6a8` (B-7 config opt-out), plus tranche tim ini (B-2, C-3, D, C-2 triage). Driver regresi: **56 check**; seluruh suite P0 dan suite parser/web/import terkait hijau.
