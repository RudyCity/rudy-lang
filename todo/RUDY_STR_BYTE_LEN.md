# `len(str)` menghitung karakter, bukan byte — RESOLVED (2026-12-07)

Ditemukan 2026-12-07 saat membuat `os/tools/frameqa.rdy` (agent v0.7, RudyOS).
Diperbaiki pada 2026-12-07 (Rudy 7.256.1, commit susulan): jalur byte eksplisit
ditambahkan, ditambah satu bug compiler yang jadi akar dari angka-angka aneh.

Status: **selesai**. `len(str)` tetap menghitung codepoint (semantik Python 3
untuk `str`, dan itu memang perilaku yang diinginkan untuk teks); data biner
punya jalur `bytes` eksplisit yang byte-exact.

---

## Keputusan kompatibilitas

Opsi 2 dari usulan lama dipilih: **jangan ubah `len()`/indexing/slicing `str`**
(karena itu akan merusak semantik Unicode Python). Sebagai gantinya Rudy
menyediakan jalur byte eksplisit:

| Kebutuhan | API |
|---|---|
| baca byte mentah | `open(path, "rb").read_bytes([n])` |
| baca satu baris byte | `open(path, "rb").readline_bytes()` |
| tulis byte mentah | `open(path, "wb").write_bytes(data)` (atau `write(data)`) |
| panjang byte dari str | `len_bytes(str)` / `str.bytes_len()` / `byte_len(str)` |
| buffer biner | `bytes`, `bytearray` (irisan/index/`+` sudah byte-based) |
| hash buffer biner | `hashlib.sha256(bytes)` (sha1/md5/sha512/hmac juga) |
| parse buffer biner | `struct.unpack(fmt, bytes)`, `json.loads(bytes)` |

`open(..., "rb").read()` **tidak** diubah: ia tetap mengembalikan `str` berisi
byte mentah, sehingga skrip lama (simd weight buffer, `struct.unpack` string,
`hashlib.sha256(str)`, penyalinan `read()` → `write()`) tetap berjalan.
Untuk data biner baru, gunakan `read_bytes()`.

## Gejala lama dan penyebabnya

```text
file_bytes 921615   len_lied 881153      # PPM 640x480: 15 byte header + 921600 byte pixel
len_pvd 2048                             # read(2048) OK
len(iso 965738496 B) -> 929699616        # selisih 36.038.880
```

1. **`len(str)` menghitung codepoint, bukan byte.** Bukan bug: `ObjString`
   menyimpan UTF-8 dan `len()` memakai `rudyUtf8Count` (semantik Python).
   Untuk data biner >0x7F, urutan byte yang kebetulan valid UTF-8 menyusut.
   → **fixed by design**: pakai `read_bytes()` + `len()` atas `bytes` (atau
   `len_bytes(str)` bila hanya punya `str`).
2. **Slicing blob biner ikut bergeser.** Karena `read()` mengembalikan `str`,
   `hdr[0x258:0x260]` memotong di ruang codepoint. → **fixed**: `read_bytes()`
   mengembalikan `bytes`, dan irisan `bytes` sekarang byte-based (termasuk step
   negatif). Dua tool sudah dimigrasikan:
   - `os/tools/frameqa.rdy` membaca 921.600 byte pixel dalam satu `read_bytes()`
     tanpa offset bergeser;
   - `os/tools/android-intake.rdy` sekarang membaca setup header 0x268 byte
     **sekali** lalu mengambil tiap field dengan slice absolut
     (`hdr[0x258:0x260]`), menggantikan 17 pembacaan per-field.
3. **Nilai balik fungsi jadi 0 → gate lolos diam-diam.**
   Dilaporkan sebagai bug `return`, tetapi **tidak bisa direproduksi** baik pada
   binary lama (build-werror/build-sec/build-asan, sebelum fix) maupun binary
   baru dalam probe terisolasi (helper + loop + ternary + if/else semuanya
   mengembalikan nilai benar). Yang **definitif** ditemukan dan diperbaiki
   adalah bug compiler di peephole fusi rantai konkatenasi P1-7
   (`OP_CONCAT_LOCAL`): ia salah mengenali ekspresi aritmetika seperti
   `value * base + digit` sebagai rantai `base + p1 + p2`, memakan operand
   `MULTIPLY`, sehingga `parse_int("32")` keluar 50 dan angka hasil perhitungan
   menjadi tidak bisa dipercaya — sangat mungkin itu yang membuat pembandingan
   gate terlihat "return 0". Pemindai fusi sekarang melacak berapa operand yang
   di-pop tiap instruksi dan membatalkan fusi begitu operand dasar (base) akan
   termakan; `a*b+c`, `(a*b)+c`, `a/b+c`, `a+b*c` kembali benar. Regression
   test: `tests/test_suite_bytes.c` (`calc(2,10,3) == 23`, akumulator loop
   `123`, plus helper return + loop/ternary). `sys.exit()` di dalam helper
   `android-intake.rdy` tetap dipertahankan sebagai pertahanan berlapis (gate
   tidak boleh bergantung pada caller yang lupa memeriksa kode balik).
4. **Sisi tulis: `open(..., "wb").write(str)` menulis UTF-8 dari `str`.** Itu
   benar untuk teks Unicode, salah untuk piksel. → **fixed**: `write_bytes`
   (menerima `bytes`/`bytearray`/`str`/list int) menulis byte mentah; `chr(255)`
   yang ditulis lewat `write_bytes(bytes([255]))` menjadi satu byte 0xFF.
   `os/tests/frameqa_test.rdy` sekarang menulis fixture PPM penuh 0–255 dan
   lulus; sebelumnya fixture dibatasi ≤127.

## Verifikasi

- `rudy os/tests/frameqa_test.rdy` — 6/6 PASS, termasuk kasus kanal penuh
  `[200, 150, 250]` (sebelumnya tidak mungkin).
- `rudy os/tools/frameqa.rdy os/build/android/preboot` — output identik dengan
  baseline (1454 warna, 640x480→1024x768, delta settle) tetapi tanpa workaround
  ukuran byte.
- `rudy os/tools/android-intake.rdy os/build/android/android-x86_64-9.0-r2.iso --check os/tests/android_bootparams.golden`
  — 14/14 field PASS, sha256 ISO `f7eb8fc5…` sama dengan `certutil`.
- `rudy_test --filter=Byte` — suite bytes/bytearray diperluas (roundtrip
  0–255, irisan byte, `len_bytes`, `struct`/`hashlib`/`json` atas bytes).

## Catatan tersisa (bukan bug, keputusan desain)

- `read()` pada file biner tetap `str`; jangan pakai `len()`/slicing-nya untuk
  offset biner. Gunakan `read_bytes()`.
- `len(str)` tetap jumlah codepoint; `len_bytes()` untuk jumlah byte.
- `rudy format` pada revisi ini belum cocok dengan gaya sumber yang ada
  (menghapus baris kosong antar definisi, `return[`), jadi file yang diubah di
  atas mengikuti gaya sekitarnya secara manual.
