# Studi Rune (rune-rs): Kenapa Cepat dan Kodenya Rapi

Catatan riset, 25 Desember 2026.

> **Cakupan:** yang dimaksud "Rune" di sini adalah [rune-rs/rune](https://github.com/rune-rs/rune),
> bahasa skrip dinamis yang ditanam (*embed*) di aplikasi Rust. Bukan crate Unicode `rune`,
> dan bukan runtime Rust itu sendiri.
>
> **Snapshot yang dibaca:** branch `main`, commit [`01004d6`](https://github.com/rune-rs/rune/commit/01004d6ca9dbb28ad59eca137efab3318b0910bd)
> (23 Des 2026), versi crate `0.15.0`. Hal-hal yang berubah cepat diberi tanda.

---

## Ringkasan satu halaman

| Pertanyaan | Jawaban singkat |
|---|---|
| Rune itu apa? | Bahasa skrip dinamis untuk di-embed di Rust; source `.rn` dikompilasi ke **Unit** berisi bytecode lalu dijalankan VM stack. Bukan JIT. |
| Kenapa cepat? | Bytecode lebih murah daripada menelusuri AST; loop VM `match` langsung; lokal relatif frame; operand hasil bisa langsung ditulis ke slot tujuan; nilai skalar *inline* tanpa alokasi heap; panggilan lokal lewat offset. |
| Kenapa cepat dikompilasi? | Codegen sengaja lugas; item hanya dikompilasi kalau di-query (lazy), jadi fungsi mati tidak pernah jadi bytecode. |
| Kenapa kodenya rapi? | Instruksi dimodelkan sebagai satu enum + `match` ekshaustif; error dan alokasi memakai `Result`; modul dipisah per tanggung jawab; boilerplate dibangkitkan makro; CI ketat (fmt, clippy, test, doc-test, Miri). |
| Apakah selalu lebih cepat? | Tidak. Target penulis: performa setara Lua/Python, belum JIT ([foreword](https://rune-rs.github.io/book/foreword.html)). Data benchmark resmi terbaru malah menunjukkan Rune lebih lambat dari Rhai di microbenchmark `eval`, meski lebih cepat di `primes`. |
| Adakah `unsafe`? | Ada, terutama di allocator dan tipe `Any`/`Shared<T>`. Jadi "rapi" bukan berarti "tanpa unsafe"; unsafe diisolasi dan kontraknya didokumentasikan ([Safety](https://rune-rs.github.io/book/safety.html)). |

---

## 1. Alur dari source ke eksekusi

```text
file .rn
  -> parse menjadi AST
  -> indexing (item, path, macro expansion lewat antrean Worker)
  -> query: item yang dirujuk dijadwalkan untuk dikompilasi
  -> assembly: AST/HIR -> instruksi VM
  -> Unit: bytecode + tabel fungsi/RTTI/konstanta/globals
  -> VM stack menjalankan instruksi
```

Sumber: [Compiler guide](https://rune-rs.github.io/book/compiler_guide.html).

Tiga detail yang penting:

1. **Kompilasi bersifat lazy.** Compiler guide memperlihatkan fungsi lokal yang tidak pernah dipanggil
   memang tidak pernah dibuatkan bytecode. Ini menurunkan waktu kompilasi dan ukuran unit.
2. **Unit adalah artefak terkompilasi.** Fungsi, konstanta, RTTI, dan global disimpan dalam map
   berbasis hash. Panggilan ke fungsi di unit yang sama dapat memakai instruksi `CallOffset`
   (langsung menuju offset program), sedangkan pemanggilan dinamis/asing memakai jalur lookup.
3. **VM-nya stack-based.** Nilai hidup di stack; setiap frame punya alamat lokal sendiri. Contoh
   instruksi `copy 0`, `clean 2`, `return` di [The stack](https://rune-rs.github.io/book/the_stack.html)
   dan [Call frames](https://rune-rs.github.io/book/call_frames.html).

Dibaca dari source snapshot ini:

- Loop eksekusi: [`crates/rune/src/runtime/vm.rs` — `run()`](https://github.com/rune-rs/rune/blob/01004d6ca9dbb28ad59eca137efab3318b0910bd/crates/rune/src/runtime/vm.rs#L3286-L3340)
- Daftar instruksi: [`crates/rune/src/runtime/inst.rs` — `enum Kind`](https://github.com/rune-rs/rune/blob/01004d6ca9dbb28ad59eca137efab3318b0910bd/crates/rune/src/runtime/inst.rs#L87-L130)
- Model nilai: [`crates/rune/src/runtime/value.rs`](https://github.com/rune-rs/rune/blob/01004d6ca9dbb28ad59eca137efab3318b0910bd/crates/rune/src/runtime/value.rs#L72-L93)

---

## 2. Kenapa cepat

### 2.1 Bytecode + loop VM yang tipis

VM tidak menelusuri AST. `run()` mengambil satu instruksi, memajukan `ip`, lalu `match inst.kind`
ke operasi yang sesuai. Ini jalur eksekusi yang pendek dan mudah di-inline oleh compiler Rust.
Instruksi `CallOffset` menghindari pencarian fungsi berbasis hash untuk panggilan lokal.

### 2.2 Stack frame: alamat lokal, hasil langsung ke slot

Setiap frame memblokir akses ke nilai di bawahnya. Alamat lokal seperti `copy 0` selalu dihitung
relatif terhadap dasar frame. Banyak instruksi punya operand `out`: hasil bisa langsung disimpan ke
slot tujuan atau dibuang (`Output::discard()`), tidak harus selalu push lalu pop.

Bukti kecil dari source: `run()` di atas, serta [`op_arithmetic` dan fallback protocol di `vm.rs`](https://github.com/rune-rs/rune/blob/01004d6ca9dbb28ad59eca137efab3318b0910bd/crates/rune/src/runtime/vm.rs#L1772-L1900).

### 2.3 Nilai skalar tidak selalu ke heap

`Value` adalah enum dengan varian *inline*: `Bool`, `Char`, `Signed(i64)`, `Unsigned(u64)`,
`Float(f64)`, type hash, dan beberapa lagi. Nilai dinamis (struct, vec, string, dll.) baru menunjuk
ke heap (`AnyObj`/refcounted). Ada test yang mengunci agar `size_of::<Value>()` tetap sama dengan
`Inline` dan `Option<Value>` tidak membesar.

- [inline.rs — `enum Inline`](https://github.com/rune-rs/rune/blob/01004d6ca9dbb28ad59eca137efab3318b0910bd/crates/rune/src/runtime/value/inline.rs#L17-L52)
- [value.rs — `fn size_of_value`](https://github.com/rune-rs/rune/blob/01004d6ca9dbb28ad59eca137efab3318b0910bd/crates/rune/src/runtime/value.rs#L1884-L1891)

### 2.4 Operator cepat untuk tipe primitif, fallback untuk tipe kustom

Operasi umum punya instruksi/opcode khusus. Kalau operand bukan tipe primitif, VM jatuh ke
mekanisme protocol / instance function milik tipe dinamis. Jadi kasus panas tetap terjaga, tanpa
menutup kemungkinan operator kustom.

### 2.5 Dua representasi penyimpanan instruksi: tukar memori vs waktu decode

`Unit` mendukung dua storage ([`unit.rs`](https://github.com/rune-rs/rune/blob/01004d6ca9dbb28ad59eca137efab3318b0910bd/crates/rune/src/runtime/unit.rs#L35-L42)):

- `ArrayUnit` — array `Inst` siap eksekusi; lebih besar, tanpa decode.
- `ByteCodeUnit` — byte yang di-encode; lebih hemat, tapi harus decode per instruksi
  ([`unit/byte_code.rs`](https://github.com/rune-rs/rune/blob/01004d6ca9dbb28ad59eca137efab3318b0910bd/crates/rune/src/runtime/unit/byte_code.rs#L18-L42)).

Ini contoh keputusan rekayasa yang jujur: "compact bytecode" dan "kecepatan eksekusi" bisa
bertabrakan, jadi keduanya disediakan dan bisa dipilih. Di snapshot ini `DefaultStorage` adalah
`ArrayUnit` kecuali cfg `rune_byte_code` aktif.

### 2.6 Waktu kompilasi juga dihitung sebagai "cepat"

Tidak ada optimizer berat yang mengubah segalanya sebelum jalan. Compiler guide menyebut codegen
naif yang "therefore fast!". Ini trade-off: startup cepat dan kode compiler sederhana, dengan
optimasi berat diserahkan ke versi berikutnya. Penulis pernah menulis target masa depan memakai
Cranelift, tetapi snapshot ini **belum JIT**.

### 2.7 Angka benchmark resmi — dan batasnya

Dashboard: [rune-rs.github.io/rune/dev/bench/](https://rune-rs.github.io/rune/dev/bench/), data:
[`data.js`](https://rune-rs.github.io/rune/dev/bench/data.js) (pembaruan 24 Des 2026 05:00 UTC,
commit sama dengan snapshot).

Angka terbaru untuk pasangan Rune vs Rhai:

| Benchmark | Rune | Rhai | Catatan |
|---|---:|---:|---|
| `eval/rune` vs `eval/rhai` | 1.052 ns/iter | 846 ns/iter | Rune ~24% lebih lambat |
| `primes/rune` vs `primes/rhai` | 3.724 ms/iter | 6.327 ms/iter | Rune ~1,7x lebih cepat |
| `fib_15` | 162 µs/iter | — | hanya Rune |
| `fib_20` | 1,785 ms/iter | — | hanya Rune |

Angka ini milik mesin GitHub Actions, bukan laptopmu, dan microbenchmark hanya mewakili pola itu.
Kesimpulan yang jujur: Rune **bukan** pemenang universal; klaim "cepat" yang benar adalah
"arsitekturnya efisien dan biaya kompilasinya rendah untuk interpreter dinamis".

### 2.8 Bukan soal kecepatan: budget dan batas memori

VM memakai satu izin budget per instruksi (`budget::take()` di loop `run()`); host bisa membatasi
memori lewat allocator fallible `rune-alloc`. Ini bukan akselerator, tapi fitur penting kalau
script tidak dipercaya. Batasan ini hanya berlaku bila native function host juga kooperatif
([Sandboxing](https://rune-rs.github.io/book/sandboxing.html)).

---

## 3. Kenapa kodenya rapi

### 3.1 Invalid state dibuat sulit diwakili

Semua instruksi adalah varian dari satu `enum Kind` dengan field bernama (`inst.rs`). VM wajib
`match` semuanya; menambah instruksi membuat compiler menunjuk semua tempat yang belum ditangani.
Tampilan instruksi untuk disassembler di-derive lewat makro `InstDisplay`, jadi nama opcode dan
formatnya tidak ditulis dua kali.

### 3.2 Error itu eksplisit

API memakai `Result` dan `?`; `VmError` membawa `kind` terstruktur (alamat, tipe, field, dsb.),
bukan string serampangan. Alokasi pun fallible: `try_push`, `try_clone`, `alloc::Result`.
`rune-alloc` adalah versi koleksi yang bisa gagal dengan rapi dan bisa dibatasi.

Ini penting untuk kode rapi: **kegagalan adalah bagian dari tipe**, bukan if-else tersembunyi.

### 3.3 Batas modul mengikuti tanggung jawab

Workspace dipecah menjadi crate kecil, misalnya `rune` (compiler + VM + runtime), `rune-core`
(tipe inti), `rune-alloc` (koleksi fallible + limit), `rune-macros` (derive/embedding macros),
`rune-modules` (modul native), `rune-cli`, `rune-languageserver`, `rune-wasm`, dan `rune-tracing`.
Folder compiler juga dipecah per pekerjaan: `assemble`, `scopes`, `breaks`, `needs`, `slab`.

### 3.4 Guardrail di dalam mesin

Akses stack di luar frame akan menjadi error (`StackError`/`VmErrorKind::StackError`), bukan
pembacaan memori liar. Call frame juga mengharuskan stack frame kosong saat kembali. Dokumen
[Call frames](https://rune-rs.github.io/book/call_frames.html) menyebut ini sengaja sebagai
pengaman terhadap bug compiler (defense-in-depth), **bukan** batas keamanan penuh.

### 3.5 Dokumen, test, dan CI sebagai pengunci kualitas

- `#![deny(missing_docs)]`, `#![deny(rustdoc::broken_intra_doc_links)]` di crate utama.
- CI menjalankan `cargo fmt --all -- --check`, `cargo clippy --all-features --all-targets`,
  `cargo test --all-targets --all-features`, `cargo test --doc`, job MSRV (Rust 1.100), dan
  **Miri** untuk `rune`, `rune-core`, dan `rune-alloc` — tepatnya crate yang banyak kode unsafe-nya.
  `RUSTFLAGS=-D warnings` juga dipasang di CI.
  Lihat [`.github/workflows/ci.yml`](https://github.com/rune-rs/rune/blob/01004d6ca9dbb28ad59eca137efab3318b0910bd/.github/workflows/ci.yml).
- Ada formatter bawaan (`rune fmt`) dan language server untuk konsistensi script `.rn`.

### 3.6 Unsafe ada, tapi dikurung dan diberi kontrak

`Shared<T>` (mirip `Rc<RefCell<T>>` plus dynamic borrow checking), `AnyObj`, dan allocator memakai
unsafe. Halaman [Safety](https://rune-rs.github.io/book/safety.html) mendokumentasikan invarian
yang dijaga; Miri menjadi jaring pengaman. Ini pola yang bisa ditiru: **unsafe sedikit mungkin,
satu tempat, kontrak ditulis, diuji dengan alat khusus**.

### 3.7 Konsistensi bahasa untuk penulis script

Rune sengaja "terasa seperti Rust tanpa tipe": `?`, pattern matching, struct/enum, trait, module,
macro, async/await, `select`, generator. Formatter dan LSP membuat gaya kode seragam. Jadi
kerapian bukan hanya di kode implementasi; bahasanya juga menyediakan alat untuk menulis kode rapi.

---

## 4. Yang bisa diuji/diadopsi untuk Rudy

Bagian ini berisi ide yang bisa diuji/diadopsi untuk Rudy. Semua perlu diukur dulu dengan benchmark Rudy.

**Status 25 Des 2026:** anggaran instruksi VM (bagian dari ide 2) sudah
diimplementasikan sebagai fitur opt-in; lihat
[`vm-instruction-budget.md`](vm-instruction-budget.md). Guardrail kedalaman
rekursi juga sudah ditambahkan lewat `sys.setrecursionlimit`; lihat
[`recursion-limit.md`](recursion-limit.md). Batas memori belum.

1. **Guardrail frame.** Cek batas akses stack per call frame dan error sebagai VM error, lalu
   uji dengan negative test. Rune memakai ini untuk menangkap bug compiler lebih awal.
2. **Anggaran instruksi + batas memori per eksekusi.** Cocok untuk menjalankan script yang tidak
   dipercaya; butuh counter yang murah dan tidak mengganggu loop panas.
3. **Kompilasi lazy per item.** Hanya buat bytecode untuk fungsi yang di-query; bisa mempercepat
   cold start dan mengecilkan artefak.
4. **Dua storage bytecode.** Simpan byte ter-encode untuk distribusi, atau array instruksi untuk
   eksekusi; ukur ongkos decode-nya sebelum memilih default.
5. **Nilai skalar inline + opcode khusus + fallback.** Pastikan operasi angka kecil tidak
   mengalokasi heap, dan tipe kustom tetap bisa lewat protocol/dunder.
6. **Metadata opcode satu sumber.** Generate disassembler/validator dari definisi opcode yang
   sama supaya tidak ada tabel yang basi.
7. **Kualitas sebagai gerbang CI.** Formatter, linter, doc-test, MSRV, dan uji memori/UB untuk
   kode unsafe. Ini lebih murah daripada debugging miscompilation.

---

## 5. Cara lanjut belajar (urutan baca yang disarankan)

1. [Foreword](https://rune-rs.github.io/book/foreword.html) — tujuan desain dan target performa.
2. [The stack](https://rune-rs.github.io/book/the_stack.html) → [Call frames](https://rune-rs.github.io/book/call_frames.html) — model eksekusi.
3. [Compiler guide](https://rune-rs.github.io/book/compiler_guide.html) — alur kompilasi.
4. [Sandboxing](https://rune-rs.github.io/book/sandboxing.html) + [Safety](https://rune-rs.github.io/book/safety.html) — batas dan unsafe.
5. Source: `runtime/vm.rs` (loop `run`), `runtime/inst.rs`, `runtime/value*`, `compile/v2/assemble.rs`,
   `runtime/unit/byte_code.rs`, lalu `benches/`.

Coba juga dari clone:

```sh
cargo run --bin rune -- run script.rn --dump --trace
cargo bench
```

Catatan toolchain: snapshot ini mensyaratkan Rust 1.100 (`rust-version = "1.100"` di Cargo.toml).
Mesin sesi ini punya rustc 1.94, jadi build tidak dilakukan di sesi studi ini; angka benchmark di
atas diambil dari data resmi proyek, bukan dari pengukuran lokal.

---

## Sumber utama

- Repo: <https://github.com/rune-rs/rune>
- Buku: <https://rune-rs.github.io/book/>
- README (highlights): <https://github.com/rune-rs/rune/blob/main/README.md>
- Data benchmark: <https://rune-rs.github.io/rune/dev/bench/data.js>
- CI: <https://github.com/rune-rs/rune/blob/01004d6ca9dbb28ad59eca137efab3318b0910bd/.github/workflows/ci.yml>
