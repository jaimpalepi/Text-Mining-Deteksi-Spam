# TextGuard — Cara Menjalankan Aplikasi

TextGuard adalah aplikasi web untuk melihat dan menguji preprocessing teks, melatih model deteksi spam, mengklasifikasikan pesan, dan membuat ringkasan teks. Backend menggunakan Flask dan frontend menggunakan HTML, CSS, serta JavaScript.

## Prasyarat

- Python 3.10–3.12 (disarankan)
- Visual Studio Code
- Ekstensi Live Server di VS Code, atau Python untuk menjalankan server web lokal

Jalankan perintah berikut dari folder utama repository.

## 1. Siapkan dan jalankan backend

Buka terminal PowerShell, lalu jalankan:

```powershell
cd .\Backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
python app.py
```

Backend tersedia di `http://localhost:5000`. Biarkan terminal ini tetap terbuka. Pastikan API aktif dengan membuka `http://localhost:5000/api/health`; respons normal berisi `"status": "ok"`.

Jika PowerShell menolak aktivasi virtual environment, jalankan perintah ini pada terminal yang sama, lalu aktifkan kembali:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 2. Buka frontend

Di VS Code, buka folder utama repository. Klik kanan `Frontend\index.html`, lalu pilih **Open with Live Server**. Buka alamat yang ditampilkan Live Server, biasanya `http://127.0.0.1:5500/Frontend/index.html`.

Alternatif tanpa ekstensi Live Server: buka terminal kedua dari folder utama repository dan jalankan:

```powershell
python -m http.server 5500 --directory Frontend
```

Kemudian buka `http://127.0.0.1:5500/index.html`.

Indikator di sidebar akan menunjukkan **Server aktif** jika frontend berhasil terhubung ke backend. Alamat backend dapat diubah di `assets\js\config.js`.

## 3. Periksa dataset dan latih model

1. Pilih menu **Dataset**, pilih CSV, lalu klik **Periksa Dataset** untuk melihat kolom dan contoh isinya.
2. Pilih **Training Model** dan unggah file CSV yang sama pada halaman tersebut.
3. Untuk dataset bawaan `Dataset\spam_email_dataset.csv`, gunakan:
   - Kolom teks: `Message`
   - Kolom label: `Spam/Ham`
   - Test size: `0.2`
   - Random state: `42`
4. Klik **Mulai Training SVM** dan tunggu sampai metrik serta confusion matrix tampil.

Ukuran maksimum upload adalah **64 MiB**. Dataset bawaan berukuran sekitar **55 MiB**. Model hasil training disimpan di `Backend\models\spam_model.joblib`, sehingga dapat dimuat kembali saat backend dijalankan ulang.

## 4. Gunakan fitur aplikasi

- **Preprocessing:** masukkan teks untuk melihat hasil pemrosesan.
- **Deteksi Spam:** latih model terlebih dahulu, lalu masukkan satu pesan atau beberapa pesan (satu pesan per baris).
- **Ringkasan Teks:** masukkan teks, tentukan rasio dan jumlah maksimum kalimat, lalu buat ringkasan.
- **Evaluasi Model:** lihat metrik training dan confusion matrix.
- **Riwayat Analisis:** melihat aktivitas yang disimpan secara lokal pada browser.

## Masalah umum

- **Indikator server tidak aktif:** pastikan backend masih berjalan di terminal dan alamat di `assets\js\config.js` adalah `http://localhost:5000`.
- **Upload mendapat HTTP 413:** file melampaui batas upload 64 MiB.
- **Model belum tersedia saat deteksi:** lakukan training terlebih dahulu.
- **Perubahan backend belum terlihat:** hentikan server dengan `Ctrl+C`, lalu jalankan kembali `python app.py`.

Untuk menghentikan server backend atau server web lokal, tekan `Ctrl+C` pada terminal yang menjalankannya.
