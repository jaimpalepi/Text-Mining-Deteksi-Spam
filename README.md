# TextGuard — Aplikasi Deteksi Spam

TextGuard adalah aplikasi web untuk melatih dan menggunakan model klasifikasi pesan spam. Pengguna dapat mengunggah CSV, memilih dataset yang akan digunakan, memilih satu metode ekstraksi fitur, melihat evaluasi, lalu menguji pesan baru. Aplikasi menyediakan antarmuka berbahasa Indonesia dan backend REST API berbasis Flask.

## Fitur utama

- Upload satu atau beberapa file CSV, kemudian memilih dataset dari daftar upload pada tab browser.
- Pratinjau dataset dan contoh hasil preprocessing.
- Pilihan metode training: **TF-IDF**, **Word2Vec**, atau **FastText**. Antarmuka menjalankan hanya metode yang dipilih; TF-IDF menjadi pilihan default dan biasanya paling cepat.
- Progress bar training yang menampilkan persentase dan tahap yang sedang berlangsung, termasuk epoch embedding untuk Word2Vec/FastText.
- Pembagian data training/pengujian secara stratified dengan rasio 80:20.
- Evaluasi Accuracy, Precision, Recall, F1-score, classification report, dan confusion matrix.
- Prediksi satu pesan atau sekumpulan pesan.
- Penyimpanan model agar dapat digunakan kembali setelah backend dimulai ulang.

## Struktur project

```text
Project/
├── Backend/
│   ├── app.py                 # Flask REST API, upload, preview, training, dan prediksi
│   ├── text_mining.py         # Preprocessing, ekstraksi fitur, training, dan evaluasi
│   ├── requirements.txt       # Dependency Python
│   ├── test_workflow.py       # Tes alur upload, training, evaluasi, dan reset
│   ├── models/                # Model dan hasil evaluasi yang dibuat saat aplikasi berjalan
│   └── uploads/               # Folder legacy untuk upload versi lama
├── Dataset/
│   ├── emails.csv             # Dataset bahasa Inggris: kolom text dan spam
│   └── email_spam_indo.csv    # Dataset bahasa Indonesia: kolom Pesan dan Kategori
├── Frontend/
│   ├── index.html             # Entry point aplikasi web
│   └── assets/
│       ├── css/style.css      # Styling
│       └── js/
│           ├── app.js         # Navigasi halaman dan alur UI
│           ├── config.js      # URL backend
│           ├── components/    # Komponen antarmuka
│           ├── pages/         # Renderer halaman
│           └── services/      # Pemanggilan REST API
└── README.md
```

Upload baru disimpan di `%LOCALAPPDATA%\TextGuard\uploads` (Windows), di luar workspace supaya perubahan file tidak membuat Live Server me-refresh halaman. Model tersimpan di `Backend\models\spam_model.joblib`; ringkasan hasil metode tersimpan di `Backend\models\comparison_results.json`. File tersebut dibuat setelah training dan tidak perlu ditambahkan ke repository.

## Algoritma dan metode

Semua metode menggunakan **LinearSVC** sebagai classifier. Perbedaan metode ada pada cara pesan diubah menjadi fitur numerik:

| Metode | Representasi teks | Catatan |
|---|---|---|
| **TF-IDF** | Bobot kata dan pasangan kata (unigram dan bigram), maksimal 10.000 fitur | Cepat dan menjadi pilihan default |
| **Word2Vec** | Melatih embedding kata berukuran 100 dengan konteks 5 kata, lalu merata-ratakan vektor kata untuk mewakili pesan | Training embedding dilakukan pada dataset |
| **FastText** | Seperti Word2Vec, tetapi embedding juga mempertimbangkan potongan/subword kata | Dapat menangani variasi kata; training biasanya lebih lama daripada TF-IDF |

Word2Vec menggunakan arsitektur CBOW, sedangkan FastText menggunakan Skip-gram; keduanya dilatih selama 20 epoch. Ketiga metode dapat dilatih satu per satu dari antarmuka. Endpoint backend juga masih mendukung `feature_method=all` untuk menjalankan perbandingan ketiga metode.

### Preprocessing

Teks diubah ke huruf kecil, URL dan alamat email diganti token khusus, angka panjang dinormalisasi, kemudian teks ditokenisasi dan stopword dihapus. Sastrawi digunakan untuk stemming bahasa Indonesia. Backend memeriksa hingga 1.000 teks pertama untuk mengenali korpus yang dominan berbahasa Inggris; stemming dilewati pada korpus Inggris agar proses lebih cepat. Mode preprocessing model disimpan dan digunakan kembali saat prediksi.

Label dataset dinormalisasi menjadi dua kelas internal: `spam` dan `ham` (ditampilkan sebagai **Spam** dan **Tidak Spam**). Contoh nilai label yang dikenali meliputi `spam`/`ham`, `1`/`0`, `yes`/`no`, dan `not spam`. Baris tanpa teks, label kosong, atau label yang tidak dikenali tidak digunakan untuk training.

## Alur proses dan cara kerja

1. **Upload:** pilih satu atau beberapa CSV. Backend menyimpan setiap file dengan ID unik, membaca header serta sampel data, dan mencoba mendeteksi kolom teks dan label.
2. **Pilih dataset:** pilih salah satu file yang diunggah. Frontend menampilkan nama, jumlah baris, kolom, dan pratinjau. Untuk CSV yang sangat lebar, pratinjau dibatasi agar halaman tetap responsif.
3. **Pilih metode dan training:** pilih TF-IDF, Word2Vec, atau FastText lalu mulai training. Progress bar diperbarui dari status backend selama data dibersihkan, preprocessing, pembentukan fitur, fitting classifier, evaluasi, dan penyimpanan model. Untuk Word2Vec/FastText, progress juga menampilkan epoch embedding. Backend membaca dataset, membersihkan data, melakukan preprocessing, membagi data secara stratified menjadi 80% training dan 20% pengujian dengan `random_state=42`, lalu menjalankan tahapan berikut untuk metode yang dipilih:
   - **TF-IDF:** teks training diubah menjadi bobot unigram dan bigram. Bobot memperhitungkan seberapa sering suatu istilah muncul pada pesan serta seberapa jarang istilah itu muncul di seluruh dataset. Implementasi memakai maksimal 10.000 fitur dan sublinear term frequency. Hasilnya berupa vektor sparse yang menunjukkan istilah penting pada setiap pesan.
   - **Word2Vec:** model CBOW mempelajari vektor dense 100 dimensi dengan menebak kata berdasarkan kata-kata di sekitarnya (window 5). Vektor semua kata dalam satu pesan dirata-ratakan menjadi satu vektor pesan.
   - **FastText:** model Skip-gram mempelajari vektor dense 100 dimensi dengan menebak kata-kata di sekitar sebuah kata (window 5). Selain kata utuh, FastText menggunakan potongan karakter/subword untuk membentuk representasi kata, sehingga variasi atau kata yang jarang ditemui dapat memiliki representasi yang lebih berguna. Vektor kata dalam pesan juga dirata-ratakan menjadi vektor pesan.
   
   Setelah representasi fitur terbentuk, **LinearSVC** belajar membuat batas pemisah antara kelas spam dan tidak spam dari data training. Saat prediksi, pesan direpresentasikan dengan vectorizer atau embedding hasil training yang sama, kemudian posisi vektornya terhadap batas tersebut menentukan kelas.
4. **Evaluasi:** model memprediksi data pengujian yang tidak dipakai saat fitting. Backend menghitung metrik dan confusion matrix, lalu menyimpan model, metrik, metode, dan contoh evaluasi.
5. **Deteksi:** teks baru melewati preprocessing yang sama, diubah memakai vectorizer/embedding dari model tersimpan, lalu diklasifikasikan sebagai spam atau tidak spam.

Contoh alasan prediksi pada halaman evaluasi merupakan sinyal yang dipakai model, bukan penjelasan sebab-akibat yang pasti. Untuk TF-IDF, aplikasi menampilkan kata/frasa yang paling mendukung prediksi; untuk Word2Vec/FastText, alasan menjelaskan representasi embedding yang digunakan.

## Menjalankan aplikasi

### 1. Menjalankan backend

Gunakan Python 3.10–3.12. Dari PowerShell pada folder project:

```powershell
cd .\Backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
python app.py
```

Backend berjalan di `http://localhost:5000`. Periksa status melalui `http://localhost:5000/api/health`.

### 2. Menjalankan frontend

Dengan ekstensi Live Server di VS Code, klik kanan `Frontend\index.html` lalu pilih **Open with Live Server**. Atau, dari folder project jalankan di terminal lain:

```powershell
python -m http.server 5500 --directory Frontend
```

Buka alamat yang diberikan, misalnya `http://127.0.0.1:5500/index.html`. Frontend mengakses backend di `http://localhost:5000`, yang dapat diubah pada `Frontend\assets\js\config.js`.

### 3. Menggunakan aplikasi

1. Buka halaman **Dataset**, pilih CSV, lalu klik **Upload Dataset**.
2. Pilih dataset dari daftar dan periksa pratinjau serta kolom teks/label yang terdeteksi.
3. Pilih metode training lalu klik **Mulai Training**.
4. Buka **Preprocessing**, **Training Model**, atau **Evaluasi Model** untuk memeriksa proses dan hasil.
5. Buka **Deteksi Spam** untuk menguji pesan dengan model yang sudah dilatih.

Dataset harus berupa CSV dengan teks pesan dan label spam/tidak spam. Dataset bawaan memakai `emails.csv` (`text`, `spam`) dan `email_spam_indo.csv` (`Pesan`, `Kategori`). Ukuran upload maksimum adalah 64 MiB.

## REST API

Backend menyediakan endpoint utama berikut:

| Method | Endpoint | Fungsi |
|---|---|---|
| `GET` | `/api/health` | Status backend |
| `POST` | `/api/dataset/preview` | Upload CSV dan mengambil metadata/pratinjau |
| `POST` | `/api/dataset/reset` | Menghapus dataset aktif serta mereset model dan evaluasi |
| `POST` | `/api/preprocess` | Melihat hasil preprocessing satu teks |
| `POST` | `/api/train` | Melatih model dari dataset yang sudah diunggah atau CSV langsung |
| `GET` | `/api/train/progress/<progress_id>` | Mengambil persentase dan tahap training yang sedang berjalan |
| `POST` | `/api/predict` | Prediksi satu pesan |
| `POST` | `/api/predict/batch` | Prediksi beberapa pesan |
| `POST` | `/api/summarize` | Membuat ringkasan ekstraktif |
| `GET` | `/api/model/info` | Status model, metrik, dan hasil evaluasi |

Pada request `/api/train`, `feature_method` menerima `tfidf`, `word2vec`, `fasttext`, atau `all`. Default backend adalah `tfidf`.

## Pengujian

Jalankan tes workflow backend dari PowerShell:

```powershell
cd .\Backend
python -m unittest test_workflow
```

Tes mencakup alur upload, inferensi dataset, training, hasil evaluasi, reset model, serta default metode training. Untuk uji manual API, buka `http://localhost:5000/api/health` atau kirim request ke endpoint menggunakan Postman.

## Reset aplikasi

Di halaman Dataset, pilih dataset lalu klik **Hapus Dataset Ini** dan konfirmasi. Tindakan ini menghapus file upload terpilih serta model/evaluasi, tetapi tidak menghapus dataset sumber di folder `Dataset` atau upload lain. Upload lama di `Backend\uploads` mungkin berasal dari versi terdahulu; upload baru berada di `%LOCALAPPDATA%\TextGuard\uploads`.