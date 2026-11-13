# TextGuard Frontend

Frontend HTML, CSS, dan JavaScript murni untuk backend Flask Text Mining.

## Menjalankan

1. Pastikan backend berjalan pada `http://localhost:5000`.
2. Buka folder frontend.
3. Jalankan `index.html` menggunakan Live Server di VS Code (disarankan), atau host folder ini dengan server statis.
4. Jika alamat backend berbeda, ubah `API_BASE` pada `app.js`.

## Fitur

- Dashboard status backend dan metrik model.
- Prediksi spam satu pesan.
- Prediksi spam massal (satu pesan per baris).
- Extractive text summarization.
- Upload dataset CSV dan training model.
- Tampilan confusion matrix.

## Catatan

Backend Flask harus mengaktifkan CORS. Backend yang dibuat pada project ini sudah menggunakan `flask-cors`. Pastikan backend dan frontend menggunakan alamat yang sesuai. Frontend ini tidak menyimpan dataset atau pesan di browser secara permanen.
