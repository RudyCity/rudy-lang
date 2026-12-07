# `len(str)` menghitung karakter, bukan byte (workaround: `struct.unpack`)

Ditemukan 2026-12-07 saat membuat `os/tools/frameqa.rdy` (agent v0.7, RudyOS).

## Gejala

```text
file_bytes 921615   len_lied 881153      # PPM 640x480: 15 byte header + 921600 byte pixel
len_pvd 2048                             # read(2048) OK
len(iso 965738496 B) -> 929699616        # selisih 36.038.880
```

- `open(path, "rb").read()` mengembalikan isi **utuh** — `hashlib.sha256()` atas string
  itu menghasilkan digest yang sama persis dengan `certutil`/`sha256sum` (diverifikasi
  pada ISO Android-x86 921 MiB: `f7eb8fc5…`), dan `struct.unpack` dengan jumlah byte
  eksplisit membaca semua byte.
- Tetapi `len()` mengembalikan jumlah **karakter hasil decoding**, bukan jumlah byte.
  Untuk data biner (>0x7F) angkanya lebih kecil, dan selisihnya tidak konstan.

Akibatnya: setiap kode yang memakai `len(data)` sebagai ukuran byte akan memotong data
(loop piksel, parser biner, pengecekan ukuran file). Ini bukan sekadar kosmetik —
`struct.unpack("<N B", px)` dengan `N = len(px)` hanya mengembalikan N byte pertama.

## Workaround saat ini

- Ukuran byte diambil dari `os.path.getsize(path)` atau dari header format (mis.
  `w*h*3` untuk PPM), tidak pernah dari `len()`.
- `struct.unpack("<N B", …)` dipakai untuk konversi cepat byte → int (≈20 ms untuk
  921.600 byte; loop `ord()` per karakter ≈40x lebih lambat dan tidak terpakai).

## Usulan perbaikan di RudyLang

Pilih salah satu (perlu keputusan kompatibilitas):

1. `len()` pada `str` biner mengembalikan panjang byte (perilaku Python 3 untuk
   `bytes`, bukan `str`) — paling konsisten dengan cara `open(...,"rb")` dipakai.
2. Tambahkan `str.bytes_len()` / `len_bytes(str)` dan dokumentasikan `len()` sebagai
   jumlah karakter, sehingga kode biner punya jalur eksplisit.

## Lebih parah dari `len()`: slice blob biner ikut bergeser

Ditemukan saat menambah `--bootproto` (parser header bzImage) ke
`os/tools/android-intake.rdy`:

```text
fh.seek(base); hdr = fh.read(0x260)   # 608 byte diminta
len(hdr)                              # 606 karakter
hdr[0x258:0x260]                      # 6 karakter -> struct.unpack gagal
```

- `read(n)`/slicing bekerja pada **string hasil decode**, jadi region yang
  mengandung byte >0x7F menyusut dan **semua offset setelahnya bergeser**.
  Untuk data ASCII (PVD ISO, header PPM) hasilnya byte-exact — itu sebabnya
  parser ISO dan `frameqa.rdy` tetap benar.
- Konsekuensi: parsing biner dengan offset tetap tidak bisa diandalkan pada satu
  pembacaan besar.

Workaround yang dipakai sekarang: baca **per field** dengan `seek` absolut +
`read(lebar)` (kecil, biasanya ASCII/narrow). Hasilnya benar — terbukti pada
Android-x86: `protocol 2.13`, `code32_start 0x100000`, `init_size 27,111,424`,
`cmdline_size 2047`, `initrd_addr_max 0x7fffffff` — dan pembacaan yang tetap
ter-decode pendek dilaporkan "unreadable", bukan sampah.

## Nilai balik fungsi jadi 0 → gate lolos diam-diam (paling berbahaya)

Ditemukan pada `os/tools/android-intake.rdy --check` (fixture golden):

```text
check_golden()  -> fails=1, checks=14   (tercetak "1 mismatch")
rc_bp = check_golden(...)               # rc_bp == 0   <-- salah
proses exit 0                           # gate FAIL dilaporkan sebagai sukses
```

- Nilai balik helper dengan `return 0 if <kondisi> else 1` (dan juga bentuk
  `if/else` + `return rc`) teramati menjadi **0** walaupun kondisinya gagal,
  ketika helper dipanggil dari `main()`. Di skrip terpisah bentuk yang sama
  berfungsi benar, jadi ini bergantung konteks (fungsi + perulangan).
- Dampaknya bukan kosmetik: alat gate bisa melaporkan FAIL namun keluar dengan
  status 0, sehingga CI/agent menganggapnya lulus.

Workaround yang dipakai: panggil `sys.exit(1)` **di dalam** helper saat gagal
(tidak bergantung pada nilai balik). Sudah diverifikasi: kasus gagal exit 1,
kasus benar exit 0.

Terkait: aritmetika indeks string di dalam loop juga tidak dapat dipercaya —
`parse_int("32")` sempat menghasilkan `50` (base 16) walau guard base-16 tidak
terpenuhi. Karena itu perbandingan golden dibuat **tekstual** (render heksadesimal
di kedua sisi), bukan numerik.

## Sisi tulis: `open(..., "wb").write()` meng-encode UTF-8

Ditemukan saat membuat fixture uji `os/tests/frameqa_test.rdy`:

```text
tulis 4 piksel RGB (255,0,0)  -> file 27 byte (harusnya 23)   # 4 byte ekstra
tulis nilai <= 127            -> byte-exact
```

- `write()` pada berkas `"wb"` meng-encode string sebagai UTF-8, jadi `chr(255)`
  menjadi 2 byte (`0xC3 0xBF`). Berkas biner (PPM, ISO, screenshot) jadi rusak.
- Workaround saat ini: fixture memakai nilai kanal ≤ 127 sehingga UTF-8 = 1 byte.
  Itu cukup untuk uji logika, tetapi **bukan** penulis biner yang benar.

## Usulan perbaikan di RudyLang

- `open(path, "wb").write(str)` harus menulis byte mentah (tanpa encoding), atau
  sediakan `write_bytes()` / `struct.pack()` yang mengembalikan buffer biner dan
  `file.write_buffer()`.
- Setelah ada, fixture `frameqa_test.rdy` bisa memakai nilai 0–255 penuh dan
  `os/tools/frameqa.rdy` bisa dipakai untuk menulis artefak bukti (PPM) sendiri.

Setelah ada, `os/tools/frameqa.rdy` dan `os/tools/android-intake.rdy` dapat
menyederhanakan perhitungan ukuran (tetap boleh memakai `struct` untuk kecepatan).
