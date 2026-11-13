# Backend Text Mining: Deteksi Spam dan Text Summarization

Backend menggunakan Flask (Python), NLTK, Sastrawi, TF-IDF, LinearSVC, dan extractive summarization.

## 1. Persiapan

Disarankan menggunakan Python 3.10–3.12.

```bash
python -m venv .venv
```

Aktifkan virtual environment:

Windows:
```bash
.venv\Scripts\activate
```

Linux/macOS:
```bash
source .venv/bin/activate
```

Install dependency:
```bash
pip install -r requirements.txt
```

Unduh stopwords NLTK:
```bash
python -c "import nltk; nltk.download('stopwords')"
```

Jalankan server:
```bash
python app.py
```

Server berjalan di `http://localhost:5000`.

## 2. Format dataset

CSV minimal memiliki dua kolom: `text` dan `label`.

```csv
text,label
"Selamat! Anda memenangkan hadiah, klik tautan ini","spam"
"Halo, jadi rapat kelompok hari ini?","ham"
```

Label yang dikenali: `spam`/`ham`, `1`/`0`, `yes`/`no`.
Untuk dataset dengan nama kolom berbeda, kirim `text_column` dan `label_column` saat training.

**Penting:** gunakan dataset yang memiliki label benar. Jangan memasukkan kolom label ke fitur teks. Pisahkan data latih dan uji; endpoint training melakukan stratified split.

## 3. Endpoint API

### GET `/api/health`
Memeriksa server.

### POST `/api/preprocess`
JSON:
```json
{"text":"Selamat Anda memenangkan hadiah!"}
```

### POST `/api/train`
`multipart/form-data`:
- `file`: file CSV
- `text_column`: opsional, default `text`
- `label_column`: opsional, default `label`
- `test_size`: opsional, default `0.2`
- `random_state`: opsional, default `42`

Contoh cURL:
```bash
curl -X POST http://localhost:5000/api/train \
  -F "file=@dataset_spam.csv" \
  -F "text_column=text" \
  -F "label_column=label"
```

### POST `/api/predict`
JSON:
```json
{"text":"GRATIS! Klik link ini untuk klaim hadiah"}
```

### POST `/api/predict/batch`
JSON:
```json
{"texts":["Pesan pertama","Pesan kedua"]}
```

### POST `/api/summarize`
JSON:
```json
{"text":"Kalimat pertama. Kalimat kedua. Kalimat ketiga.","ratio":0.3,"max_sentences":5}
```

### GET `/api/model/info`
Menampilkan status model dan metrik training terakhir.

## 4. Catatan metodologi

- TF-IDF hanya di-fit pada data training, lalu data testing ditransformasikan dengan vectorizer yang sama untuk mencegah data leakage.
- SVM menggunakan `LinearSVC` dan `class_weight="balanced"`.
- Precision, Recall, dan F1 dihitung dengan kelas `spam` sebagai kelas positif.
- `decision_score` adalah skor keputusan SVM, **bukan probabilitas**.
- Summarization pada versi awal adalah extractive berbasis jumlah bobot TF-IDF per kalimat, bukan model generatif.
- Preprocessing saat prediksi harus identik dengan preprocessing saat training.
- Sesuaikan daftar stopwords dan aturan preprocessing setelah memeriksa karakteristik dataset.
- Untuk eksperimen akademik, dokumentasikan sumber dataset, jumlah data, distribusi kelas, pembagian data, dan parameter model.

## 5. Contoh pengujian cepat

Buka `http://localhost:5000/api/health` di browser. Untuk POST request, gunakan Postman atau Thunder Client di VS Code.
