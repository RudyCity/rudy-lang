# Rudy Lang RML23 — audit source LFM3 dan BitNet yang belum di-commit

**Tanggal:** 2026-11-04 (Asia/Jakarta). **Workspace:** G:/project/rudy-lang. **Branch:** master. **HEAD:** 3999440c56d607948489f3e8aeecd68b357b7f02.
**Keputusan audit:** **scoped compile/regression PASS; release NO-GO**. Source masih dirty, tidak dibuat worktree baru dan tidak ada commit/push/instalasi global dalam audit ini.

## 1. Lingkup dan identitas build

- Tracked diff saat awal audit: **48 file** berubah, sekitar 3.124 baris ditambah dan 510 dihapus. Ini mencakup perubahan LFM3, BitNet, beberapa komponen CUDA/autograd dan Python compatibility yang **bukan** milik kedua subsistem; jangan mencampurnya dalam satu commit.
- Snapshot terbatas berupa SHA256 **51 source/headers terpilih** disimpan di ignored build/rml23-lfm3-bitnet-audit/source-digest-before.json. **0/51 berubah** sampai pemeriksaan pasca-uji dan HEAD tetap sama. Ini bukan manifest transitive dependency lengkap, bukan clean checkout.
- MSVC CMake Release Windows rudy_test.exe baru: SHA256 **4319f3f482ad105f4e1a2329d2c240e2f526d3f3b1da7a776b26f2c180b94dc1**.
- Ubuntu WSL GCC CMake Release rudy_test baru: SHA256 **cd82511bdec62435722fc84c3f2bdf7762bf3aa12c2275735072eae7972055a0**.
- Kedua executable mendaftarkan **232 suite**. Build berasal dari source dirty yang sama, menggunakan dua compiler/platform yang berbeda. Windows build menampilkan warning MSVC tetapi target selesai; Linux binary benar-benar dibangun dan didaftarkan ulang.
- Pemeriksaan git diff --check selesai dengan exit 0. File lain milik agen lain tidak dimodifikasi.

## 2. Eksekusi regresi source saat ini

| Area | Windows fresh binary | Linux fresh binary |
|---|---|---|
| Suite 1–222 (komponen umum) | **222/222 PASS**; exit 0; log lengkap per-suite | **222/222 PASS**; exit 0; footer lengkap, tiap nama PASS direkonsiliasi dari dua rerun plus log utama |
| Suite 224–232 (LFM3 dan versi) | **9/9 PASS**; GGUF asli wajib hadir | **9/9 PASS**; GGUF asli wajib hadir |
| Suite 223 (testNativeInferenceSuite; heavy BitNet/full model) | **TIDAK DIULANG** | **TIDAK DIULANG** |
| Total suite yang diuji dari 232 | **231/232 lulus** | **231/232 lulus** |

### Keutuhan log Linux

Log Linux run 1–222 mengandung footer 222/222 PASS dan exit 0, tetapi hanya memuat 101 baris PASS individual mulai suite 122 karena bagian output awal tidak terjaga. Untuk tidak mengklaim 222 catatan individual dari log yang tidak lengkap, RML23 mengulang suite 1–60 (60/60 PASS) dan 61–121 (61/61 PASS) dalam dua proses terpisah. Penyatuan 60 + 61 + 101 menghasilkan **222 nama suite unik**, persis cocok dengan daftar Windows. Audit JSON menyimpan SHA setiap log dan informasi shard. Ini **bukan** klaim monolithic clean-tree 232/232.

Raw output tersimpan di ignored build/rml23-lfm3-bitnet-audit/ dengan nama windows-first222.log, windows-lfm3-tail9.log, linux-first222.log, linux-first60.log, linux-61-121.log, linux-lfm3-tail9.log. JSON evidence: docs/audits/2026-11-04-rudy-rml23-lfm3-bitnet-fresh-build-audit-evidence.json.

## 3. LFM3 — source, model asli dan numerik

Source aktif mencakup bounded CPU matvec scratch, worker admission, opt-in Q6 AVX2 direct dot, FP32/F16 KV cache, time-major/streaming attention, checkpoint rollback, UTF-8 token streaming, 24-layer inference, dan diagnostic top-5. Jalur real GGUF pada Windows dan Linux lulus suite terkait. Efek setiap flag eksperimen **tidak** berarti lolos quality/release default.

GGUF yang diuji adalah LiquidAI LFM3-1.7B **Q4_K_M** read-only dengan SHA256 **3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4**. Kasus official native trace 8 token menunjukkan **8/8 greedy token IDs identik** Windows/Linux dan maksimum selisih logit top-1 **5.7e-6**. Ini scoped 1 prompt, **bukan** BF16 parity umum. Bukti: docs/audits/2026-11-04-rudy-rml23-lfm3-q4-win-linux-8token-parity.json.

### Quality gate tetap gagal

- Existing E33-F independent synthetic diagnostic quality top-1: **Q6_K 9/12 FAIL**, **Q8_0 9/12 FAIL**, requirement tetap **>=10/12**. Referensi: docs/audits/2026-11-03-rudy-lfm3-e33f-e35-release-interlock-no-go.json; SHA256 **3c3566977177954a533d560a440335671bda0fe36eab9e29e851b0682696d218**.
- E35 review 100 record dan synthetic holdout memiliki keterbatasan dataset/proxy scoring; human blind gold independen belum ada. Jangan menganggap prompt remediated sebagai ground truth manusia.
- Historis E36 time-major A/B melaporkan **~1.14x TTFT** pada satu long-context case dengan **537 prompt tokens aktual** (nama berkas memakai 512). Ini bukti terbatas, bukan p95 multi-seed atau sertifikasi target 4 vCPU/8 GiB pada source terbaru.

## 4. BitNet — CPU quota, POSIX, fail-atomic dan concurrency

Perubahan belum ter-commit yang spesifik BitNet berpusat pada src/ai/native/cpu/scalar.c (cache kuota Linux 50 ms per thread), tools/ai/bitnet_e29_cgroup_fixture_test.c dan tools/ai/bitnet_i2s_posix_e28_smoke.c; kernel/model utama bitnet.c tidak memiliki diff tracked pada audit ini.

Pengujian **langsung dari source Linux saat ini** sukses:

- cgroup v2 nested parent 1/2 CPU, cgroup v1 mount remap, quota unlimited, traversal rejection, serta quota refresh turun/naik dalam 50 ms.
- POSIX bounded helpers dengan 1/2/4 worker dan tiga geometri; fail-atomic pada error pthread create dan scratch allocation; parity matvec exact terhadap baseline dan zero helper leaks.
- 1/2/4/8 klien × 5 proyeksi: parity exact, peak helper thread <=3, fallback terukur. Fairness/p95 SLA global **belum** tersertifikasi; pada 8 klien max/min completion ratio sekitar 3.44 dalam fixture lokal.
- Microbench cgroup cache menunjukkan rasio wall time ~477x untuk 1.000 pembacaan cache vs uncached di WSL host ini; **bukan** klaim inferensi model 477x lebih cepat.

Bukti historis E30 menyebut full 232/232 dalam tiga proses, namun secara eksplisit menyatakan **bukan clean CI** dan full suite 223 exit code belum dicatat independen di receipt tersebut. Audit RML23 **tidak** mempromosikan hasil lama sebagai sertifikat source terbaru.

## 5. Temuan packaging yang memblokir commit tanpa inventaris

Tiga file **belum tracked oleh Git** tetapi **diperlukan** untuk kompilasi source terbaru:

1. include/rudy/ai/native/cpu/lfm3_worker_policy.h — dipakai oleh lfm3_matvec.c dan lfm3_sampling.c.
2. include/rudy/ai/native/lfm3_kv_fp16.h — dipakai oleh lfm3_forward.c, lfm3_attention.c dan source KV.
3. src/ai/native/lfm3_kv_fp16.c — sudah direferensikan di CMakeLists.txt yang masih modified.

Fresh build lokal PASS karena file ini tersedia. Jika CMakeLists dan perubahan LFM3 di-push tanpa ketiganya, **clean checkout dapat gagal build**. File fixture E36 yang belum tracked juga harus ditinjau apakah diperlukan untuk reproduksi test. Audit tidak menyalin data GGUF/model ke Git.

Selain itu terdapat perubahan shared CUDA autograd, torch, stdlib, package registry dan dua berkas python-compat; perubahan tersebut tidak boleh otomatis masuk commit LFM3 atau BitNet hanya karena ada di working tree.

## 6. Keputusan dan urutan penyelesaian

**BitNet**: numeric + cgroup + concurrency fixture pada source saat ini **PASS**, tetapi full suite 223 belum rerun dan target 4-vCPU/8-GiB Instabox + fairness belum tersertifikasi. **NO-GO produksi**.

**LFM3**: Windows/Linux regression 231/232 suite yang dieksekusi lulus, real Q4 8-token cross-OS parity lulus, namun quality Q6/Q8 top1 **9/12 FAIL**, full 232 dan clean checkout/target p95 belum lengkap. **NO-GO produksi**.

Langkah berikutnya: (1) finalisasi inventaris semua dependensi LFM3 dan pisahkan patch BitNet dari shared modifications, (2) ulang full suite 223 pada binary SHA terkini dengan log exit code dan full test assertions, (3) validasi clean source snapshot + 232/232 pada Windows/Linux, (4) lakukan quality BF16 real 32/256-step, broader ID/EN human evaluations dan target host 4 vCPU/8 GiB, (5) **baru** commit terpisah lalu rebuild/install CLI global dari commit yang sama. Jangan mengubah threshold 10/12.

**Tidak ada commit atau push** dilakukan pada audit RML23, tidak ada global Rudy CLI yang diganti, dan tidak ada worktree baru.
