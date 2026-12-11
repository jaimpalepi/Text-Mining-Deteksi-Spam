// Sesuaikan alamat ini jika backend Flask berjalan pada host/port berbeda.
export const API_BASE_URL = "http://localhost:5000";
export const API_ENDPOINTS = {
  health: "/api/health",
  // Endpoint dashboard dapat ditambahkan setelah kontrak API backend diverifikasi.
  dashboard: "/api/dashboard"
};
export const REQUEST_TIMEOUT_MS = 7000;
