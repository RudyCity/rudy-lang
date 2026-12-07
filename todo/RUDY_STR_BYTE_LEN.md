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

Setelah ada, `os/tools/frameqa.rdy` dan `os/tools/android-intake.rdy` dapat
menyederhanakan perhitungan ukuran (tetap boleh memakai `struct` untuk kecepatan).
