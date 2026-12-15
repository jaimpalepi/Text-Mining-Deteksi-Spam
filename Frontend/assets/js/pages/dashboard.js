export function renderDashboard() {
  return `
    <div class="grid stats-grid">
      ${stat("▤", "Total Email", "—", "Menunggu data dataset")}
      ${stat("⬡", "Email Spam", "—", "Menunggu distribusi label", "red")}
      ${stat("✓", "Email Tidak Spam", "—", "Menunggu distribusi label", "green")}
      ${stat("◈", "Akurasi Model", "—", "Belum ada model terlatih")}
    </div>

    <div class="grid content-grid">
      <section class="card">
        <div class="card-heading"><div><h2>Distribusi Dataset</h2><p>Perbandingan email spam dan tidak spam</p></div><span class="pill">Dataset</span></div>
        <div class="panel-placeholder"><strong>Belum ada data dataset</strong><p>Setelah modul Dataset terhubung ke API, grafik distribusi akan tampil di area ini.</p></div>
        <div class="chart-legend"><span><i class="legend-dot"></i>Spam</span><span><i class="legend-dot alt"></i>Tidak Spam</span></div>
      </section>
      <section class="card">
        <div class="card-heading"><div><h2>Status Model</h2><p>Kondisi model klasifikasi saat ini</p></div></div>
        <div class="model-status"><span class="model-symbol">◈</span><div><strong>Support Vector Machine</strong><small>TF-IDF · Linear Kernel</small></div><span class="status-badge">Belum dilatih</span></div>
        <div class="distribution">
          ${metric("Accuracy", "—")}
          ${metric("Precision", "—")}
          ${metric("Recall", "—")}
          ${metric("F1-Score", "—")}
        </div>
      </section>
    </div>

    <section class="card">
      <div class="card-heading"><div><h2>Akses Cepat</h2><p>Lanjutkan pekerjaan text mining kamu</p></div></div>
      <div class="grid quick-grid">
        ${quick("▤","Kelola Dataset","Upload dan lihat data","dataset")}
        ${quick("◈","Training Model","Latih model TF-IDF + SVM","training")}
        ${quick("⬡","Deteksi Spam","Uji pesan email","detection")}
      </div>
    </section>`;
}
function stat(icon,label,value,note,kind="") {
  const tint = kind === "red" ? "background:#fff0f1;color:#d95b69" : kind === "green" ? "background:#e9f7f1;color:#169b72" : "";
  return `<article class="card stat-card"><div class="stat-top"><span>${label}</span><span class="stat-icon" style="${tint}">${icon}</span></div><div class="stat-value">${value}</div><div class="stat-note">${note}</div></article>`;
}
function metric(label,value) { return `<div class="distribution-row"><div class="distribution-meta"><span>${label}</span><strong>${value}</strong></div><div class="progress"><span style="width:0%"></span></div></div>`; }
function quick(icon,title,desc,page) { return `<a class="quick-link" href="#${page}"><span class="quick-icon">${icon}</span><span><strong>${title}</strong><small>${desc}</small></span></a>`; }
