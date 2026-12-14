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

## Endpoint

- `GET /api/health` — status server.
- `POST /api/dataset/preview` — membaca header, jumlah baris, distribusi label, dan sampel CSV (multipart field `file`).
- `POST /api/preprocess` — preprocessing teks (JSON `text`).
- `POST /api/train` — training model dari CSV (multipart `file`, `text_column`, `label_column`, `test_size`, `random_state`).
- `POST /api/predict` — prediksi satu pesan.
- `POST /api/predict/batch` — prediksi banyak pesan.
- `POST /api/summarize` — extractive summarization.
- `GET /api/model/info` — status model dan metrik training.

Model disimpan di `models/spam_model.joblib`. File model tidak disertakan di repository; lakukan training untuk membuatnya.
Training memeriksa 1.000 teks pertama untuk membedakan korpus dominan bahasa Inggris. Sastrawi dilewati untuk korpus Inggris agar training lebih cepat; mode preprocessing yang sama disimpan bersama model dan digunakan saat prediksi.
