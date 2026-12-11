# TextGuard — Fondasi Frontend

Frontend dasar TextGuard menggunakan HTML, CSS, dan Vanilla JavaScript (ES Modules).

## Struktur
- `index.html` — kerangka aplikasi.
- `assets/css/style.css` — desain global dan responsif.
- `assets/js/config.js` — konfigurasi alamat API.
- `assets/js/services/api.js` — komunikasi HTTP ke Flask.
- `assets/js/components/toast.js` — notifikasi.
- `assets/js/pages/dashboard.js` — tampilan dashboard.
- `assets/js/app.js` — navigasi dan inisialisasi aplikasi.

## Menjalankan
1. Jalankan backend Flask pada `http://localhost:5000`.
2. Buka folder ini di VS Code.
3. Jalankan `index.html` menggunakan Live Server.
4. Pastikan endpoint `GET /api/health` tersedia pada backend.

Jika endpoint health backend berbeda, ubah `API_ENDPOINTS.health` di `assets/js/config.js`.

## Catatan integrasi
Endpoint selain `/api/health` belum dihubungkan karena kontrak API backend perlu diverifikasi terlebih dahulu. Angka statistik dashboard sengaja menggunakan placeholder agar tidak menampilkan metrik palsu.
