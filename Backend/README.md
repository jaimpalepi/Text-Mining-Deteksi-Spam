# TextGuard Backend

## Menjalankan backend (Windows / PowerShell)

```powershell
cd Backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
python app.py
```

Backend berjalan di `http://localhost:5000`.
Ukuran maksimum upload CSV adalah 64 MiB; dataset bawaan proyek berukuran sekitar 55 MiB.
Upload baru disimpan di `%LOCALAPPDATA%\TextGuard\uploads` agar Live Server tidak memuat ulang frontend saat berkas berubah. Upload lama di `Backend\uploads` tetap dapat digunakan.

## Endpoint

- `GET /api/health` — status server.
- `POST /api/dataset/preview` — unggah CSV dengan multipart `file` untuk menerima metadata, daftar kolom, dan pratinjau hingga 12 kolom. Kirim `dataset_id`, `filename`, `text_column`, dan `label_column` pada request berikutnya untuk memvalidasi pilihan kolom dan menerima hingga 8 contoh preprocessing.
- `POST /api/dataset/reset` — menghapus dataset aktif dan mereset model/evaluasi (JSON `dataset_id`).
- `POST /api/preprocess` — preprocessing teks (JSON `text`).
- `POST /api/train` — training model dari dataset yang sudah diunggah (multipart `dataset_id`, `text_column`, `label_column`, `feature_method`, `test_size`, `random_state`), atau langsung dari `file`. `feature_method` dapat diisi `tfidf`, `word2vec`, `fasttext`, atau `all`; default-nya `tfidf`.
- `GET /api/train/progress/<progress_id>` — persentase, tahap, dan status training. Kirim `progress_id` 32 karakter heksadesimal pada request training untuk memantau proses tersebut.
- `POST /api/predict` — prediksi satu pesan.
- `POST /api/predict/batch` — prediksi banyak pesan.
- `POST /api/summarize` — extractive summarization.
- `GET /api/model/info` — status model, metrik training, dan hingga 50 contoh evaluasi per kelas prediksi beserta fitur teks yang paling mendukung prediksi.

Model disimpan di `models/spam_model.joblib`. File model tidak disertakan di repository; lakukan training untuk membuatnya.
Training memeriksa 1.000 teks pertama untuk membedakan korpus dominan bahasa Inggris. Sastrawi dilewati untuk korpus Inggris agar training lebih cepat; mode preprocessing yang sama disimpan bersama model dan digunakan saat prediksi.
Evaluasi menghitung metrik dari seluruh data uji. Contoh yang disertakan dalam respons dibatasi hingga 50 data yang diprediksi spam dan 50 yang diprediksi ham. Fitur teks yang ditampilkan adalah sinyal model, bukan penjelasan sebab-akibat yang pasti.
