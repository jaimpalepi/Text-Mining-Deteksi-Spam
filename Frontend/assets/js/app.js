import { api } from "./services/api.js";
import { renderDashboard } from "./pages/dashboard.js";
import { showToast } from "./components/toast.js";

const pageInfo = {
  dashboard: ["Dashboard", "Analisis Spam"],
  dataset: ["Dataset", "Upload, validasi, dan eksplorasi dataset email."],
  preprocessing: ["Preprocessing", "Tinjau tahapan pembersihan dan normalisasi teks."],
  training: ["Training Model", "Konfigurasi TF-IDF dan latih model Support Vector Machine."],
  detection: ["Deteksi Spam", "Klasifikasikan satu email atau sekumpulan email."],
  summarization: ["Ringkasan Teks", "Buat ringkasan otomatis dari teks atau dokumen."],
  evaluation: ["Evaluasi Model", "Tinjau metrik klasifikasi dan confusion matrix."],
  history: ["Riwayat Analisis", "Lihat aktivitas prediksi dan pemrosesan sebelumnya."]
};
const pageView = document.querySelector("#pageView");
let currentPage = "dashboard";

function renderPage(page) {
  currentPage = pageInfo[page] ? page : "dashboard";
  const [title, subtitle] = pageInfo[currentPage];
  document.querySelector("#pageTitle").textContent = title;
  document.querySelector("#pageSubtitle").textContent = subtitle;
  document.querySelector("#breadcrumbCurrent").textContent = title;
  document.querySelectorAll(".nav-link").forEach(link => {
    link.classList.toggle("active", link.dataset.page === currentPage);
  });

  if (currentPage === "dashboard") {
    pageView.innerHTML = renderDashboard();
  } else {
    pageView.innerHTML = `<section class="card"><div class="panel-placeholder"><strong>Fondasi halaman ${title}</strong><p>Kerangka navigasi sudah tersedia. Komponen dan integrasi API untuk modul ini akan dikembangkan pada tahap berikutnya.</p></div></section>`;
  }
  document.querySelector("#sidebar").classList.remove("open");
}

async function checkServer() {
  const dot = document.querySelector("#serverDot");
  const label = document.querySelector("#serverLabel");
  const address = document.querySelector("#serverAddress");
  try {
    const result = await api.health();
    dot.className = "status-dot online";
    label.textContent = "Server aktif";
    address.textContent = "localhost:5000";
    return result;
  } catch (error) {
    dot.className = "status-dot offline";
    label.textContent = "Server tidak aktif";
    address.textContent = error.name === "AbortError" ? "Waktu koneksi habis" : "localhost:5000";
    return null;
  }
}

document.querySelectorAll(".nav-link").forEach(link => {
  link.addEventListener("click", () => renderPage(link.dataset.page));
});
document.querySelector("#pageView").addEventListener("click", event => {
  const link = event.target.closest('a[href^="#"]');
  if (link) renderPage(link.getAttribute("href").slice(1));
});
document.querySelector("#refreshButton").addEventListener("click", async event => {
  const button = event.currentTarget;
  button.disabled = true;
  button.innerHTML = "<span>↻</span> Memeriksa...";
  const result = await checkServer();
  button.disabled = false;
  button.innerHTML = "<span>↻</span> Perbarui status";
  showToast(result ? "Koneksi ke backend berhasil." : "Backend belum dapat dihubungi. Periksa Flask dan alamat API.", result ? "success" : "error");
});
document.querySelector("#mobileMenu").addEventListener("click", () => {
  document.querySelector("#sidebar").classList.toggle("open");
});
document.querySelector("#todayLabel").textContent = new Intl.DateTimeFormat("id-ID", {
  weekday: "short", day: "numeric", month: "short", year: "numeric"
}).format(new Date());

window.addEventListener("hashchange", () => renderPage(location.hash.slice(1) || "dashboard"));
renderPage(location.hash.slice(1) || "dashboard");
checkServer();
