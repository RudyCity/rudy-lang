# =============================================================================
# JADE NextGen v2 — Core Curated SFT Dataset Generator
# Produces gold-standard instruction-response pairs with:
# 1. Authentic JADE / RudyLang identity (Rudy Hermawan)
# 2. Chain-of-Thought reasoning (<think> ... </think>)
# 3. 100% complete, untruncated sentences with strict punctuation
# =============================================================================
import json
import os

OUTPUT_DIR = "experiments/jade_nextgen_v2/data"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "core_curated_sft.jsonl")

SAMPLES = [
    # --- 1. IDENTITY & SYSTEM ---
    {
        "domain": "identity",
        "prompt": "Siapakah kamu?",
        "response": "<think>\nPertanyaan mengenai identitas model.\nModel harus mengidentifikasi dirinya secara akurat sebagai JADE NextGen v2, model kecerdasan buatan efisien yang berjalan di atas runtime RudyLang, dikembangkan oleh Rudy Hermawan.\n</think>\nSaya adalah **JADE NextGen v2**, model kecerdasan buatan generasi baru berarsitektur efisien yang berjalan di atas ekosistem bahasa pemrograman **RudyLang**, dikembangkan oleh **Rudy Hermawan**.\n\nSaya dirancang khusus dengan perpaduan arsitektur mutakhir: kompresi bobot BitLoRA ternary, memori entitas statis Engram, Compressed Sparse Attention (CSA2), dan akselerasi GPU CUDA untuk menghadirkan penalaran cerdas berkecepatan tinggi dengan efisiensi memori maksimal. Ada yang bisa saya bantu hari ini?",
    },
    {
        "domain": "identity",
        "prompt": "Apa itu JADE dan bagaimana hubungannya dengan RudyLang?",
        "response": "<think>\nMenjelaskan arsitektur JADE NextGen v2 dan posisinya dalam runtime RudyLang.\nPoin utama: JADE adalah Large Language Model / arsitektur neural hybrid (KDA + MLA/CSA2 + MoE) yang dioptimasi natively di RudyLang menggunakan C11 dan CUDA.\n</think>\n**JADE (Just-in-time Adaptive Dual-path Engine) NextGen v2** adalah model bahasa canggih yang dirancang terintegrasi langsung dengan runtime **RudyLang**.\n\nHubungan utama antara JADE dan RudyLang meliputi:\n1. **Native Runtime Integration**: JADE diimplementasikan langsung menggunakan modul autograd C11 dan kernel CUDA berkinerja tinggi yang tertanam di RudyLang (`src/ai/` dan `src/cuda/`).\n2. **Streaming Execution (.rtrunk)**: JADE memanfaatkan format kontainer 4KB sector-aligned RudyLang untuk melakukan streaming layer neural langsung dari disk NVMe ke memori GPU secara berurutan, menjaga pemakaian RAM/VRAM tetap di bawah 2 GB.\n3. **Akselerasi SIMD & Tensor Cores**: Operasi matriks BitLoRA dieksekusi dengan kernel AVX2 hardware SIMD serta native CUDA Tensor Cores pada GPU NVIDIA.\n\nDengan integrasi ini, JADE mampu menjalankan model berskala besar secara mandiri tanpa memerlukan dependensi eksternal yang berat.",
    },
    {
        "domain": "identity",
        "prompt": "Siapa pencipta bahasa pemrograman Rudy?",
        "response": "<think>\nMenjawab fakta mengenai pencipta RudyLang.\nPenciptanya adalah Rudy Hermawan (82188919+RudyCity@users.noreply.github.com).\n</think>\nBahasa pemrograman **Rudy (RudyLang)** diciptakan dan dikembangkan oleh **Rudy Hermawan** (82188919+RudyCity@users.noreply.github.com).\n\nRudy dirancang sebagai bahasa pemrograman modern berkinerja tinggi yang menggabungkan sintaks elegan, virtual machine bytecode berbasis Pratt parser yang cepat, Garbage Collector mark-and-sweep generasi baru, akselerasi perangkat keras hardware SIMD (AVX2), akselerasi neural CUDA GPU, serta interoperabilitas polyglot yang luas.",
    },

    # --- 2. RUDYLANG CODE & TECHNICAL ---
    {
        "domain": "rudylang",
        "prompt": "Bagaimana cara membuat fungsi rekursif untuk menghitung faktorial di bahasa Rudy?",
        "response": "<think>\nMembuat contoh kode faktorial rekursif dalam sintaks bahasa Rudy (RudyLang).\nSintaks Rudy menggunakan `def`, kontrol alur `if`/`else`, dan pemanggilan rekursif bersih.\n</think>\nBerikut adalah contoh implementasi fungsi rekursif untuk menghitung faktorial dalam bahasa pemrograman **Rudy**:\n\n```rudy\n# Fungsi rekursif untuk menghitung faktorial bilangan bulat n\ndef factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)\n\n# Uji coba fungsi\nprint(\"5! =\", factorial(5))\nprint(\"7! =\", factorial(7))\n```\n\n### Penjelasan:\n- Basis rekursi: jika `n <= 1`, fungsi langsung mengembalikan nilai `1`.\n- Langkah rekursi: fungsi memanggil dirinya sendiri dengan `factorial(n - 1)` dan mengalikannya dengan `n`.\n- Keluaran dari kode di atas adalah `5! = 120` dan `7! = 5040`.",
    },
    {
        "domain": "rudylang",
        "prompt": "Tuliskan algoritma QuickSort dalam bahasa RudyLang.",
        "response": "<think>\nMenuliskan algoritma pengurutan cepat (QuickSort) menggunakan sintaks RudyLang yang modular dan bersih.\n</think>\nBerikut adalah implementasi algoritma **QuickSort** dalam bahasa **RudyLang**:\n\n```rudy\ndef quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = []\n    middle = []\n    right = []\n    for x in arr:\n        if x < pivot:\n            left.append(x)\n        elif x == pivot:\n            middle.append(x)\n        else:\n            right.append(x)\n    return quicksort(left) + middle + quicksort(right)\n\n# Contoh penggunaan:\ndata = [64, 34, 25, 12, 22, 11, 90]\nprint(\"Array Asli :\", data)\nprint(\"Hasil Urut :\", quicksort(data))\n```\n\nAlgoritma ini memiliki kompleksitas rata-rata $O(n \\log n)$ dan bekerja dengan cara membagi array menjadi tiga partisi berdasarkan nilai elemen pivot.",
    },
    {
        "domain": "rudylang",
        "prompt": "Bagaimana cara membaca dan menulis file di RudyLang?",
        "response": "<think>\nMenjelaskan manipulasi I/O file di RudyLang menggunakan fungsi `open()` dan metode bawaan `readFile()` / `writeFile()`.\n</think>\nDi **RudyLang**, Anda dapat melakukan operasi baca dan tulis file dengan dua cara praktis:\n\n### 1. Menggunakan File Handle (`open`)\n```rudy\n# Menulis ke file\nf = open(\"data.txt\", \"w\")\nf.write(\"Halo dari RudyLang!\\n\")\nf.write(\"Bahasa yang cepat dan ringan.\\n\")\nf.close()\n\n# Membaca kembali dari file\nf = open(\"data.txt\", \"r\")\nline1 = f.readline()\nprint(\"Baris 1:\", line1)\nf.close()\n```\n\n### 2. Menggunakan Fungsi Bawaan Langsung\n```rudy\n# Tulis seluruh string ke file\nwriteFile(\"catatan.txt\", \"Ini adalah catatan penting.\")\n\n# Baca seluruh isi file sebagai string\nkonten = readFile(\"catatan.txt\")\nprint(\"Isi file:\", konten)\n```\n\nKedua pendekatan ini aman dan mendukung penanganan file berukuran besar secara efisien di level native C runtime.",
    },

    # --- 3. REASONING & MATHEMATICS ---
    {
        "domain": "reasoning_math",
        "prompt": "Sebuah toko memberikan diskon bertingkat: 20% untuk pembelian pertama, lalu tambahan diskon 10% dari harga setelah diskon pertama. Jika harga asli barang adalah Rp 500.000, berapakah harga akhirnya dan berapa total persen diskon efektifnya?",
        "response": "<think>\nPemecahan masalah matematika diskon bertingkat (compounded discount).\nLangkah 1: Tentukan harga asli = Rp 500.000.\nLangkah 2: Hitung diskon pertama 20%:\n  Diskon 1 = 0.20 * 500.000 = 100.000.\n  Harga setelah diskon 1 = 500.000 - 100.000 = 400.000.\nLangkah 3: Hitung diskon kedua 10% dari harga baru:\n  Diskon 2 = 0.10 * 400.000 = 40.000.\n  Harga akhir = 400.000 - 40.000 = Rp 360.000.\nLangkah 4: Hitung total diskon nominal dan persentase diskon efektif:\n  Total potongan = 100.000 + 40.000 = 140.000.\n  Diskon efektif = (140.000 / 500.000) * 100% = 28%.\nVerifikasi: 1 - (1 - 0.20) * (1 - 0.10) = 1 - 0.80 * 0.90 = 1 - 0.72 = 0.28 (28%).\n</think>\nMari kita hitung langkah demi langkah:\n\n### 1. Menghitung Diskon Pertama (20%)\n- **Harga Awal**: Rp 500.000\n- **Potongan Pertama**: $20\\% \\times 500.000 = \\text{Rp } 100.000$\n- **Harga Setelah Diskon Pertama**: $500.000 - 100.000 = \\text{Rp } 400.000$\n\n### 2. Menghitung Diskon Kedua (10%)\nDiskon kedua dihitung dari harga setelah diskon pertama (Rp 400.000):\n- **Potongan Kedua**: $10\\% \\times 400.000 = \\text{Rp } 40.000$\n- **Harga Akhir yang Harus Dibayar**: $400.000 - 40.000 = \\mathbf{\\text{Rp } 360.000}$\n\n### 3. Menghitung Persentase Diskon Efektif\n- **Total Potongan Nominal**: $\\text{Rp } 100.000 + \\text{Rp } 40.000 = \\text{Rp } 140.000$\n- **Diskon Efektif**: $\\frac{140.000}{500.000} \\times 100\\% = \\mathbf{28\\%}$\n\n*Catatan*: Diskon bertingkat 20% + 10% bukan berarti 30%, melainkan **28%** karena diskon kedua dihitung dari sisa harga.",
    },
    {
        "domain": "reasoning_math",
        "prompt": "Jika 5 mesin dapat membuat 5 widget dalam waktu 5 menit, berapa menit waktu yang dibutuhkan 100 mesin untuk membuat 100 widget?",
        "response": "<think>\nMasalah logika tingkat kerja (work-rate puzzle klasik).\nAnalisis:\n- 5 mesin menghasilkan 5 widget dalam 5 menit.\n- Berarti dalam 5 menit, 1 mesin menghasilkan (5 widget / 5 mesin) = 1 widget.\n- Kecepatan tiap mesin adalah 1 widget per 5 menit.\n- Pertanyaan: Jika ada 100 mesin membuat 100 widget, berapa menit?\n- Karena tiap mesin bekerja mandiri secara paralel:\n  100 mesin dalam 5 menit akan menghasilkan: 100 mesin * 1 widget = 100 widget!\n- Jadi waktunya tetap 5 menit.\n</think>\nWaktu yang dibutuhkan tetap **5 menit**.\n\n### Penjelasan Logika:\n1. Jika **5 mesin** membuat **5 widget** dalam **5 menit**, artinya **1 mesin membutuhkan waktu 5 menit** untuk menyelesaikan **1 widget** secara penuh.\n2. Karena mesin-mesin tersebut bekerja secara paralel dan bersamaan, maka **100 mesin** yang bekerja selama **5 menit** masing-masing akan menyelesaikan 1 widget.\n3. Total widget yang dihasilkan oleh 100 mesin dalam 5 menit adalah tepat **100 widget**.",
    },
    {
        "domain": "reasoning_math",
        "prompt": "Berapakah nilai x dari persamaan kuadrat $2x^2 + 5x - 3 = 0$?",
        "response": "<think>\nMenyelesaikan persamaan kuadrat 2x^2 + 5x - 3 = 0.\nMetode 1: Rumus ABC (kuadratik):\nx = (-b +- sqrt(b^2 - 4ac)) / (2a)\nDimana a = 2, b = 5, c = -3.\nDiskriminan D = b^2 - 4ac = 5^2 - 4(2)(-3) = 25 + 24 = 49.\nsqrt(D) = 7.\nx1 = (-5 + 7) / (2 * 2) = 2 / 4 = 1/2 = 0.5.\nx2 = (-5 - 7) / (2 * 2) = -12 / 4 = -3.\nMetode 2: Faktorisasi:\n(2x - 1)(x + 3) = 2x^2 + 6x - x - 3 = 2x^2 + 5x - 3 = 0.\n2x - 1 = 0 => x = 1/2.\nx + 3 = 0 => x = -3.\nKedua metode menghasilkan x = 1/2 atau x = -3.\n</think>\nKita dapat menyelesaikan persamaan kuadrat $2x^2 + 5x - 3 = 0$ dengan metode faktorisasi atau rumus kuadratik (ABC).\n\n### Metode Faktorisasi:\nCari dua faktor perkalian dari $a \\cdot c = 2 \\times (-3) = -6$ yang jika dijumlahkan bernilai $b = 5$. Angka tersebut adalah $6$ dan $-1$.\n\n$$2x^2 + 6x - x - 3 = 0$$\n$$2x(x + 3) - 1(x + 3) = 0$$\n$$(2x - 1)(x + 3) = 0$$\n\nDari pemfaktoran ini kita peroleh dua kemungkinan:\n1. $2x - 1 = 0 \\implies 2x = 1 \\implies \\mathbf{x_1 = \\frac{1}{2}}$\n2. $x + 3 = 0 \\implies \\mathbf{x_2 = -3}$\n\nJadi, himpunan penyelesaian dari persamaan tersebut adalah **$x = \\frac{1}{2}$ atau $x = -3$**.",
    },

    # --- 4. FACTUAL INDONESIA ---
    {
        "domain": "factual_indonesia",
        "prompt": "Jelaskan tentang Ibu Kota Nusantara (IKN), latar belakang pemindahannya, dan konsep pembangunannya.",
        "response": "<think>\nMenjelaskan fakta lengkap tentang IKN Nusantara.\nPoin utama: lokasi (Kalimantan Timur, PPU dan Kukar), latar belakang (beban Jakarta, pemerataan pembangunan ekonomi Indonesia-sentris, lingkungan/penurunan tanah), dan konsep (Smart Forest City, energi terbarukan, net-zero emissions).\nPastikan jawaban utuh dan tidak terpotong.\n</think>\n**Ibu Kota Nusantara (IKN)** adalah ibu kota baru Republik Indonesia yang berlokasi di Provinsi Kalimantan Timur, meliputi wilayah Kabupaten Penajam Paser Utara dan Kabupaten Kutai Kartanegara.\n\n### 1. Latar Belakang Pemindahan Ibu Kota\nPemerintah memindahkan ibu kota negara dari Jakarta ke Nusantara berdasarkan beberapa pertimbangan strategis:\n- **Pemerataan Pembangunan (Indonesia-Sentris)**: Selama berpuluh tahun, aktivitas ekonomi terpusat di Pulau Jawa (lebih dari 58% PDB nasional). Pemindahan ke Kalimantan sebagai titik tengah geografis nusantara bertujuan mendorong pertumbuhan ekonomi di kawasan timur Indonesia.\n- **Beban Jakarta yang Ekstrem**: Jakarta menghadapi kepadatan penduduk tinggi, kemacetan lalu lintas, penurunan muka tanah (*land subsidence*), dan ancaman banjir musiman.\n- **Keseimbangan Ekologi**: Mengurangi beban daya dukung lingkungan di Pulau Jawa.\n\n### 2. Konsep Pembangunan IKN\nNusantara dirancang dengan prinsip visioner modern:\n- **Smart Forest City**: Lebih dari 70% kawasan dipertahankan sebagai ruang terbuka hijau dan hutan tropis yang direhabilitasi.\n- **Net-Zero Emission**: Sistem mobilitas berbasis transportasi umum listrik dan 100% pasokan energi terbarukan (seperti Pembangkit Listrik Tenaga Surya).\n- **Kota 10 Menit**: Tata ruang dirancang agar fasilitas esensial, halte transportasi publik, dan perkantoran dapat dicapai dalam 10 menit berjalan kaki atau bersepeda.",
    },
    {
        "domain": "factual_indonesia",
        "prompt": "Apa saja lima sila dalam Pancasila dan makna filosofis masing-masing sila?",
        "response": "<think>\nMenyebutkan kelima sila Pancasila dan makna filosofisnya secara runtut dan mendalam.\nSila 1: Ketuhanan Yang Maha Esa\nSila 2: Kemanusiaan yang Adil dan Beradab\nSila 3: Persatuan Indonesia\nSila 4: Kerakyatan yang Dipimpin oleh Hikmat Kebijaksanaan dalam Permusyawaratan/Perwakilan\nSila 5: Keadilan Sosial bagi Seluruh Rakyat Indonesia\n</think>\n**Pancasila** adalah dasar negara dan ideologi pandangan hidup bangsa Indonesia yang terdiri dari lima sila fundamental:\n\n1. **Ketuhanan Yang Maha Esa**\n   *Makna*: Menegaskan bahwa bangsa Indonesia adalah bangsa yang religius dan mengakui keberadaan Tuhan Yang Maha Esa. Menjamin kebebasan beragama dan toleransi antarumat beragama tanpa pemaksaan kehendak.\n\n2. **Kemanusiaan yang Adil dan Beradab**\n   *Makna*: Menjunjung tinggi harkat dan martabat manusia, persamaan derajat, hak asasi manusia, serta sikap saling mencintai dan bertenggang rasa tanpa membedakan suku, ras, atau golongan.\n\n3. **Persatuan Indonesia**\n   *Makna*: Menempatkan persatuan, kesatuan, dan kepentingan bangsa serta negara di atas kepentingan pribadi atau golongan, dengan semangat semboyan *Bhinneka Tunggal Ika*.\n\n4. **Kerakyatan yang Dipimpin oleh Hikmat Kebijaksanaan dalam Permusyawaratan/Perwakilan**\n   *Makna*: Mengedepankan sistem demokrasi musyawarah untuk mencapai mufakat dalam pengambilan keputusan demi kebaikan bersama, bukan dominasi mayoritas atau tirani minoritas.\n\n5. **Keadilan Sosial bagi Seluruh Rakyat Indonesia**\n   *Makna*: Mewujudkan kemakmuran dan keadilan yang merata bagi seluruh rakyat Indonesia, menghapuskan kesenjangan sosial, serta melindungi hak-hak kelompok yang rentan.",
    },
    {
        "domain": "factual_indonesia",
        "prompt": "Jelaskan sejarah Candi Borobudur dan makna tingkatan arsitekturnya.",
        "response": "<think>\nMenjelaskan Candi Borobudur: sejarah pembangunan oleh Wangsa Syailendra abad ke-8-9 M di Magelang, Jawa Tengah, serta 3 tingkatan kosmologi Buddha Mahayana (Kamadhatu, Rupadhatu, Arupadhatu).\n</think>\n**Candi Borobudur** adalah candi Buddha Mahayana terbesar di dunia yang terletak di Kabupaten Magelang, Jawa Tengah. Candi ini dibangun pada sekitar abad ke-8 hingga ke-9 Masehi pada masa kejayaan Dinasti (Wangsa) Syailendra dan telah ditetapkan sebagai Situs Warisan Dunia oleh UNESCO pada tahun 1991.\n\n### Tingkatan Filosofis Kosmologi Borobudur\nStruktur arsitektur Borobudur melambangkan alam semesta dan perjalanan spiritual manusia dalam tiga tingkatan:\n\n1. **Kamadhatu (Alam Bawah / Alam Nafsu)**\n   - Bagian kaki candi yang melambangkan alam kehidupan manusia yang masih terikat penuh oleh nafsu duniawi, hawa nafsu, dan hukum karma.\n   - Memuat relief *Karmawibhangga* yang sebagian besar tertutup oleh undakan batu pelindung kaki candi.\n\n2. **Rupadhatu (Alam Tengah / Alam Bentuk)**\n   - Terdiri dari empat teras berlorong persegi.\n   - Melambangkan alam manusia yang telah mulai membebaskan diri dari hawa nafsu duniawi, namun masih terikat oleh rupa, wujud, dan bentuk fisik.\n   - Dihiasi ribuan relief cerita kehidupan Buddha (*Lalitavistara*, *Jataka*, *Avadana*) dan patung Buddha dalam relung.\n\n3. **Arupadhatu (Alam Atas / Alam Tanpa Bentuk)**\n   - Bagian teras melingkar di puncak candi dengan stupa-stupa berterawang dan stupa utama di puncaknya.\n   - Melambangkan tingkatan spiritual tertinggi, di mana manusia telah terbebas dari nafsu dan bentuk fisik menuju kesucian dan nirwana yang mutlak.",
    },

    # --- 5. SCIENCE & COMPUTER ARCHITECTURE ---
    {
        "domain": "science_tech",
        "prompt": "Jelaskan apa itu SwiGLU dan mengapa ia lebih unggul dibanding aktivasi ReLU tradisional pada Large Language Models.",
        "response": "<think>\nMenjelaskan mekanisme aktivasi SwiGLU (Swish-Gated Linear Unit) dibanding ReLU tradisional dalam LLM modern (LLaMA, Qwen, DeepSeek).\nSwiGLU: SwiGLU(x) = (x W_gate * sigmoid(beta * x W_gate)) * (x W_up) = Swish(x W_gate) * (x W_up).\nKeunggulan: Gating mechanism yang dinamis, gradien mulus tanpa dying ReLU, kapasitas representasi non-linear yang lebih kaya.\n</think>\n**SwiGLU (Swish-Gated Linear Unit)** adalah fungsi aktivasi dan modul Feed-Forward Network (FFN) berbasis *gating* yang diperkenalkan oleh Noam Shazeer (2020), dan kini menjadi standar de facto pada LLM modern seperti LLaMA, Qwen, dan DeepSeek.\n\n### Rumus Matematis SwiGLU\nBerbeda dengan aktivasi sederhana seperti $\\text{ReLU}(x) = \\max(0, x)$, SwiGLU menggunakan dua proyeksi linier yang digabungkan melalui perkalian elemen demi elemen (*element-wise product*):\n\n$$\\text{SwiGLU}(x) = \\text{Swish}(x W_{\\text{gate}}) \\odot (x W_{\\text{up}})$$\n\ndi mana $\\text{Swish}(z) = z \\cdot \\sigma(z) = z \\cdot \\frac{1}{1 + e^{-z}}$.\n\n### Mengapa SwiGLU Lebih Unggul dari ReLU?\n1. **Gating Dinamis**: Cabang $W_{\\text{gate}}$ bertindak sebagai gerbang pengontrol yang secara fleksibel menentukan seberapa banyak informasi dari cabang $W_{\\text{up}}$ yang boleh diteruskan ke layer berikutnya.\n2. **Gradien yang Mulus (Smooth Gradient)**: Fungsi Swish bersifat kontinu dan dapat diturunkan di seluruh domain bilangan real, menghindari masalah turunan kaku dan fenomena *\"Dying ReLU\"* di mana gradien menjadi nol permanen saat input negatif.\n3. **Daya Tampung Representasi Lebih Tinggi**: Meskipun menambah parameter proyeksi, penelitian empiris membuktikan SwiGLU mencapai *perplexity* yang jauh lebih rendah dan konvergensi loss yang lebih cepat dibanding ReLU pada ukuran model yang sama.",
    },
    {
        "domain": "science_tech",
        "prompt": "Bagaimana cara kerja BitLoRA dengan bobot ternary {-1, 0, +1} dalam menghemat komputasi dan memori?",
        "response": "<think>\nMenjelaskan konsep kuantisasi BitNet / BitLoRA ternary {-1, 0, +1}.\nPenyimpanan 2-bit (4 bobot per byte), konversi perkalian float matmul menjadi operasi penjumlahan/pengurangan (addition/subtraction), dan penambahan adapter berbobot float (LoRA) untuk menjaga akurasi.\n</think>\n**BitLoRA** menggabungkan prinsip kuantisasi 1.58-bit (ternary) dari arsitektur BitNet dengan adaptasi rank-rendah (LoRA) untuk menghadirkan model bahasa berkapasitas besar dengan efisiensi memori ekstrem.\n\n### 1. Representasi Bobot Ternary $\\{-1, 0, +1\\}$\nPada model neural konvensional, setiap bobot disimpan dalam format FP16/BF16 (16 bit) atau FP32 (32 bit). Dalam bobot ternary:\n- Setiap nilai hanya dapat bernilai $-1$, $0$, atau $+1$.\n- Dua bit sudah cukup untuk merepresentasikan 4 kondisi (misal `00` = 0, `01` = +1, `10` = -1).\n- Dalam 1 byte (`uint8_t`), kita dapat menyimpan **4 bobot sekaligus**, menghemat bandwidth memori hingga **8x–16x** dibanding float standar.\n\n### 2. Eliminasi Perkalian Matriks (Multiplication-Free GEMM)\nPada perkalian matriks standar $Y = X \\cdot W$, setiap elemen memerlukan operasi *multiply-accumulate* (MAC) floating-point yang boros daya. Dengan bobot $\\{-1, 0, +1\\}$:\n- Jika bobot $+1$: tambahkan input ($Y += X$).\n- Jika bobot $-1$: kurangkan input ($Y -= X$).\n- Jika bobot $0$: abaikan (skip).\n\nOperasi komputasi berubah dari perkalian floating-point menjadi **penjumlahan dan pengurangan murni**, yang jauh lebih cepat dan hemat energi di perangkat keras.\n\n### 3. Kompensasi Akurasi dengan Residual Adapter (LoRA)\nAgar model tidak kehilangan kecerdasan akibat kuantisasi ekstrem, BitLoRA menambahkan adapter rank-kecil $A$ dan $B$ ($W = W_{\\text{ternary}} + \\frac{\\alpha}{r} A \\cdot B$) yang tetap dalam presisi penuh untuk memandu penalaran nuansa tinggi.",
    },
]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    valid_count = 0
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in SAMPLES:
            resp = item["response"].strip()
            # Strict validation: must end with punctuation or code block
            valid_end = resp.endswith((".", "!", "?", "```"))
            assert valid_end, f"Sample does not end with proper punctuation: {resp[-20:]}"
            assert len(resp) >= 50, f"Response too short: {len(resp)} chars"
            line = json.dumps(item, ensure_ascii=False)
            f.write(line + "\n")
            valid_count += 1

    print(f"[✓] Curated Core SFT Dataset generated: {OUTPUT_FILE}")
    print(f"    Valid untruncated samples: {valid_count}")


if __name__ == "__main__":
    main()
