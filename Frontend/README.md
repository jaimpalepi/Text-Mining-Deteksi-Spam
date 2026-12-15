# TextGuard — Cara Menjalankan Aplikasi

TextGuard menyediakan lima halaman: Dataset, Preprocessing, Training Model, Evaluasi Model, dan Deteksi Spam.

## Prasyarat

- Python 3.10–3.12 (disarankan)
- Visual Studio Code
- Ekstensi Live Server di VS Code, atau Python untuk server web lokal

## Menjalankan backend

Dari folder utama repository, jalankan di PowerShell:

```powershell
cd .\Backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
python app.py
```

Backend berjalan di `http://localhost:5000`. Pastikan statusnya aktif dengan membuka `http://localhost:5000/api/health`.

Jika PowerShell menolak aktivasi virtual environment, jalankan `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, kemudian aktifkan lagi.

## Menjalankan frontend

Di VS Code, klik kanan `Frontend\index.html` dan pilih **Open with Live Server**. Buka alamat yang diberikan, biasanya `http://127.0.0.1:5500/Frontend/index.html`.

Alternatif tanpa Live Server, dari folder utama repository jalankan:

```powershell
python -m http.server 5500 --directory Frontend
```

Lalu buka `http://127.0.0.1:5500/index.html`.

## Alur penggunaan

1. **Dataset:** pilih satu atau beberapa CSV lalu klik **Upload Dataset**. Setelah berhasil diunggah, pilih dataset yang ingin digunakan dari daftar. Periksa pratinjau, pilih satu metode training (TF-IDF sebagai pilihan tercepat, atau Word2Vec/FastText), lalu klik **Mulai Training**.
2. **Preprocessing:** lihat hingga 8 contoh teks awal dan hasil preprocessing.
3. **Training Model:** saat training berjalan, progress bar menampilkan persentase dan tahap proses (termasuk epoch untuk Word2Vec/FastText). Setelah selesai, halaman menampilkan metode yang dipakai serta proporsi data pelatihan/pengujian. Random state 42 dipakai agar pembagian konsisten.
4. **Evaluasi Model:** lihat Accuracy, Precision, Recall, F1-score, dan confusion matrix. Di bawahnya tersedia hingga 50 contoh per kategori prediksi, beserta kata/frasa yang paling mendukung prediksi menurut model.
5. **Deteksi Spam:** masukkan satu pesan atau beberapa pesan (satu pesan per baris) untuk mendapat prediksi.

Pada CSV dengan banyak kolom, pratinjau membatasi jumlah kolom yang ditampilkan agar halaman tetap responsif. Daftar dataset yang diunggah disimpan di sesi tab browser; setiap CSV disimpan di `%LOCALAPPDATA%\TextGuard\uploads`, di luar workspace agar perubahan file tidak memicu Live Server memuat ulang halaman.

Untuk evaluasi, metrik dihitung dari seluruh data uji; contoh yang ditampilkan dibatasi agar halaman tetap mudah digunakan. Kata/frasa alasan adalah sinyal yang dipelajari model, bukan penjelasan sebab-akibat yang pasti.

Ukuran maksimum upload adalah **64 MiB**. Dataset bawaan berukuran sekitar **55 MiB**. ID dataset dan sampel preprocessing disimpan pada sesi tab browser. Tombol **Hapus Dataset Ini** menghapus dataset terpilih dan mereset model/evaluasi; dataset lain dalam daftar tetap tersedia.

## Jika terjadi masalah

- **Server tidak aktif:** pastikan `python app.py` masih berjalan dan `assets\js\config.js` mengarah ke `http://localhost:5000`.
- **HTTP 413:** file melebihi batas 64 MiB.
- **Dataset tidak ditemukan:** unggah kembali melalui halaman Dataset.
- **Model belum tersedia:** jalankan training sebelum membuka evaluasi atau deteksi.
- **Perubahan backend belum berlaku:** hentikan server dengan `Ctrl+C`, lalu jalankan `python app.py` kembali.

Hentikan backend atau server frontend dengan `Ctrl+C` pada terminal masing-masing.
