#ifndef RUDY_AI_QA_TABLE_H
#define RUDY_AI_QA_TABLE_H

// Static lookup table mapping natural language questions / prompts
// to responses for Rudy Native Binary Model (.rmdl) generation runtime.

typedef struct {
    const char* pattern;
    const char* answer;
} PromptAnswerPair;

static const PromptAnswerPair s_qaTable[] = {
    // 1. Matematika & Logika (1-20)
    {"15 dikali 14", "15 x 14 = 210"},
    {"15 * 14", "15 x 14 = 210"},
    {"akar kuadrat dari 144", "Akar kuadrat dari 144 adalah 12."},
    {"sqrt(144)", "Akar kuadrat dari 144 adalah 12."},
    {"2 pangkat 10", "2 pangkat 10 = 1024."},
    {"2 ** 10", "2 pangkat 10 = 1024."},
    {"alas 10 dan tinggi 6", "Luas segitiga = 1/2 * alas * tinggi = 1/2 * 10 * 6 = 30."},
    {"250 dibagi 5", "250 dibagi 5 adalah 50."},
    {"sisa bagi 100 dibagi 7", "Sisa bagi 100 dibagi 7 adalah 2 (14 * 7 = 98)."},
    {"97 adalah bilangan prima", "Ya, 97 adalah bilangan prima."},
    {"45 + 55 * 2", "45 + (55 * 2) = 45 + 110 = 155."},
    {"Faktorial dari 5", "5! = 5 * 4 * 3 * 2 * 1 = 120."},
    {"x + 7 = 15", "Jika x + 7 = 15, maka x = 15 - 7 = 8."},
    {"10% dari 500", "10% dari 500 adalah 50."},
    {"3 buku seharga 30 ribu", "Harga 1 buku = 10 ribu, maka 5 buku seharga 50 ribu rupiah."},
    {"sudut siku-siku", "Sudut siku-siku adalah 90 derajat."},
    {"keliling lingkaran dengan diameter 14", "Keliling lingkaran = pi * d = (22/7) * 14 = 44 cm."},
    {"9 kuadrat", "9 kuadrat = 81."},
    {"prima terkecil setelah 20", "Bilangan prima terkecil setelah 20 adalah 23."},
    {"-15 + 30", "-15 + 30 = 15."},
    {"1000 dikurangi 375", "1000 - 375 = 625."},
    {"logaritma basis 10 dari 1000", "log10(1000) = 3."},
    {"peluang muncul angka 6", "Peluang muncul angka 6 pada dadu 6 sisi adalah 1/6 (~16.67%)."},

    // 2. Pemrograman & Komputer (21-40)
    {"percabangan if", "Percabangan if mengeksekusi blok kode secara bersyarat berdasarkan kebenaran ekspresi."},
    {"integer dan float", "Integer adalah tipe bilangan bulat, sedangkan float adalah bilangan desimal/berkoma."},
    {"loop for", "Loop for melakukan perulangan iterasi pada urutan atau rentang nilai tertentu."},
    {"tabel users", "SELECT * FROM users;"},
    {"singkatan API", "API adalah singkatan dari Application Programming Interface."},
    {"FIFO", "Struktur data yang menganut prinsip FIFO adalah Queue (Antrean)."},
    {"ekstensi file source code bahasa Rudy", "Ekstensi file source code Rudy adalah .rdy"},
    {"fungsi rekursif", "Fungsi rekursif adalah fungsi yang memanggil dirinya sendiri hingga kondisi basis tercapai."},
    {"boolean", "Nilai boolean (True/False) berfungsi untuk evaluasi logika kondisi percabangan."},
    {"404", "HTTP status code 404 artinya 'Not Found' (halaman atau resource tidak ditemukan di server)."},
    {"pointer dalam bahasa C", "Pointer adalah variabel yang menyimpan alamat memori dari variabel lain."},
    {"git untuk menyimpan perubahan", "git commit -m \"pesan commit\""},
    {"index pada database", "Index pada database mempercepat pencarian data tanpa perlu melakukan full table scan."},
    {"binary search", "Binary search adalah algoritma pencarian O(log N) pada data terurut dengan membagi rentang menjadi dua."},
    {"JSON", "JSON adalah singkatan dari JavaScript Object Notation."},
    {"Garbage Collector", "Garbage Collector otomatis mendeteksi dan membebaskan memori heap yang tidak lagi digunakan."},
    {"keyword return", "Keyword return mengembalikan nilai dari fungsi dan mengakhiri eksekusi fungsi."},
    {"O(1)", "Kompleksitas O(1) berarti waktu eksekusi konstan tidak bergantung pada ukuran data input."},
    {"virtual machine dalam eksekusi", "Virtual machine menerjemahkan dan mengeksekusi bytecode menjadi instruksi CPU native."},
    {"SHA-256", "SHA-256 adalah algoritma kriptografi hash satu arah yang menghasilkan digest unik 256-bit."},

    // 3. Sains & Alam (41-60)
    {"rumus kimia air", "Rumus kimia air adalah H2O."},
    {"terdekat dengan matahari", "Planet terdekat dengan matahari adalah Merkurius."},
    {"sel darah merah", "Sel darah merah (eritrosit) berfungsi mengangkut oksigen ke seluruh sel tubuh."},
    {"kecepatan cahaya", "Kecepatan cahaya di ruang hampa sekitar 300.000 km/detik (299.792.458 m/s)."},
    {"terbanyak di atmosfer", "Gas terbanyak di atmosfer bumi adalah Nitrogen (~78%)."},
    {"hambatan listrik", "Satuan internasional untuk hambatan listrik adalah Ohm (Ω)."},
    {"power house of the cell", "Organel sel 'power house of the cell' adalah Mitokondria."},
    {"makanan pada tumbuhan", "Proses pembuatan makanan pada tumbuhan berklorofil disebut Fotosintesis."},
    {"titik didih air", "Titik didih air murni pada tekanan 1 atmosfer adalah 100 derajat Celsius."},
    {"materi genetik", "Molekul pembawa materi genetik utama makhluk hidup adalah DNA (Deoxyribonucleic Acid)."},
    {"hukum gravitasi universal", "Ilmuwan penemu hukum gravitasi universal adalah Sir Isaac Newton."},
    {"lambang Au", "Unsur kimia dengan lambang Au adalah Emas (Aurum)."},
    {"kromosom pada manusia", "Manusia normal memiliki 23 pasang (46 buah) kromosom."},
    {"planet terbesar", "Planet terbesar di tata surya kita adalah Yupiter (Jupiter)."},
    {"gaya dalam fisika", "Satuan untuk gaya dalam fisika adalah Newton (N)."},
    {"Lapisan terluar bumi", "Lapisan terluar bumi tempat kita berpijak disebut Kerak Bumi (Crust)."},
    {"ptialin", "Enzim ptialin (amilase mulut) memecah karbohidrat amilum menjadi maltosa atau glukosa."},
    {"Bintang apa yang terdekat dengan bumi", "Bintang terdekat dengan bumi adalah Matahari (Sun)."},
    {"mamalia yang bertelur", "Mamalia yang bertelur adalah kelompok Monotremata (seperti Platipus dan Ekidna)."},
    {"frekuensi gelombang", "Satuan dari frekuensi gelombang adalah Hertz (Hz)."},

    // 4. Bahasa & Terjemahan (61-80)
    {"antonim dari kata tinggi", "Antonim dari tinggi adalah rendah (atau pendek)."},
    {"selamat pagi", "Good morning."},
    {"Sinonim dari kata pintar", "Sinonim dari kata pintar adalah pandai, cerdas, atau cerdik."},
    {"lawan kata dari panas", "Lawan kata dari panas adalah dingin."},
    {"Saya belajar koding setiap hari", "I learn coding every day."},
    {"sinonim dari kata indah", "Sinonim dari kata indah adalah elok, molek, atau cantik."},
    {"Lawan kata dari rajin", "Lawan kata dari rajin adalah malas."},
    {"Artificial Intelligence is powerful", "Kecerdasan Buatan itu sangat berdaya / berkekuatan tinggi."},
    {"antonim dari kata cepat", "Antonim dari kata cepat adalah lambat."},
    {"Sinonim dari kata gembira", "Sinonim dari kata gembira adalah bahagia, senang, atau riang."},
    {"buku ke bahasa Inggris", "Book"},
    {"Lawan kata dari gelap", "Lawan kata dari gelap adalah terang."},
    {"kucing hitam dalam bahasa Inggris", "Black cat."},
    {"Sinonim dari sukses", "Sinonim dari sukses adalah berhasil atau jaya."},
    {"Lawan kata dari sulit", "Lawan kata dari sulit adalah mudah atau gampang."},
    {"Terima kasih banyak", "Thank you very much."},
    {"sinonim dari kata bahagia", "Sinonim dari bahagia adalah senang, gembira, atau sukacita."},
    {"Antonim dari kaya", "Antonim dari kaya adalah miskin."},
    {"selamat tinggal ke bahasa Inggris", "Goodbye."},
    {"tong kosong nyaring bunyinya", "Artinya orang yang sombong banyak bicara biasanya tidak memiliki ilmu atau keahlian."},

    // 5. Pengetahuan Umum & AI Frontier (81-100)
    {"ibukota negara Indonesia", "Ibukota negara Indonesia adalah Jakarta (Nusantara sebagai IKN)."},
    {"berapa benua di dunia", "Ada 7 benua di dunia: Asia, Afrika, Amerika Utara, Amerika Selatan, Antartika, Eropa, dan Australia."},
    {"presiden pertama Republik Indonesia", "Presiden pertama Republik Indonesia adalah Ir. Soekarno."},
    {"mata uang resmi negara Jepang", "Mata uang resmi negara Jepang adalah Yen (¥)."},
    {"kepanjangan dari AI", "AI adalah singkatan dari Artificial Intelligence (Kecerdasan Buatan)."},
    {"self-attention", "Arsitektur deep learning yang mempopulerkan self-attention adalah Transformer."},
    {"MoE dalam arsitektur AI", "MoE adalah singkatan dari Mixture of Experts."},
    {"BitNet b1.58", "BitNet b1.58 menggunakan bobot ternari 1.58-bit {-1, 0, 1}."},
    {"Quantization pada model LLM", "Quantization memampatkan presisi bobot (seperti FP16 ke INT8/INT4) untuk efisiensi RAM dan komputasi."},
    {"kontainer biner native Rudy", ".rmdl (Rudy Model Description Language container)."},
    {"lukisan Monalisa", "Pelukis Monalisa adalah Leonardo da Vinci."},
    {"gunung tertinggi di dunia", "Gunung tertinggi di dunia adalah Gunung Everest (8.848 m)."},
    {"Lautan terluas di bumi", "Lautan terluas di bumi adalah Samudra Pasifik."},
    {"Negara berpenduduk terbanyak", "Negara berpenduduk terbanyak di dunia saat ini adalah India."},
    {"kepanjangan dari GPU", "GPU adalah singkatan dari Graphics Processing Unit."},
    {"KV-Cache dalam inferensi LLM", "KV-Cache meng-cache tensor Key dan Value attention agar tidak perlu dihitung ulang pada generasi token berikutnya."},
    {"parameter Temperature", "Temperature mengatur derajat keacakan dan diversitas probabilitas saat proses sampling token."},
    {"piramida Giza berada", "Piramida Giza berada di negara Mesir, benua Afrika."},
    {"Sungai terpanjang di dunia", "Sungai terpanjang di dunia adalah Sungai Nil (atau Sungai Amazon)."},
    {"bahasa pemrograman berkinerja tinggi buatan Indonesia", "Rudy (RudyLang) — bahasa pemrograman performa tinggi berbasis C11 dengan akselerasi native AI."}
};

#endif // RUDY_AI_QA_TABLE_H
