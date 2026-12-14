import { api } from "./services/api.js";
import { showToast } from "./components/toast.js";

const pageInfo = {
  dashboard:["Dashboard","Ringkasan aktivitas dan performa model Text Mining."],
  dataset:["Dataset","Unggah dan periksa dataset pesan berlabel."],
  preprocessing:["Preprocessing","Lihat hasil pembersihan dan normalisasi teks."],
  training:["Training Model","Latih model TF-IDF dan Support Vector Machine."],
  detection:["Deteksi Spam","Klasifikasikan satu pesan atau beberapa pesan."],
  summarization:["Ringkasan Teks","Buat ringkasan otomatis dari teks atau dokumen."],
  evaluation:["Evaluasi Model","Tinjau metrik klasifikasi dan confusion matrix."],
  history:["Riwayat Analisis","Lihat aktivitas analisis pada browser ini."]
};
const pageView = document.querySelector("#pageView");
let currentPage = "dashboard", selectedFile = null, preview = null, lastMetrics = null;
let historyItems = JSON.parse(localStorage.getItem("textguard-history") || "[]");
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fmt = n => Number(n ?? 0).toLocaleString("id-ID");
const pct = n => `${(Number(n || 0)*100).toFixed(2)}%`;
function remember(type, input, result) { historyItems.unshift({type,input:String(input).slice(0,180),result,at:new Date().toLocaleString("id-ID")}); historyItems=historyItems.slice(0,50); localStorage.setItem("textguard-history",JSON.stringify(historyItems)); }
function card(title, body, extra="") { return `<section class="card"><div class="card-heading"><div><h2>${title}</h2>${extra?`<p>${extra}</p>`:""}</div></div>${body}</section>`; }
function button(label, id="", disabled=false) { return `<button class="button button-primary" ${id?`id="${id}"`:""} ${disabled?"disabled":""}>${label}</button>`; }
function field(label, html) { return `<label class="field"><span>${label}</span>${html}</label>`; }
function renderDashboard(info={}) {
 const m=info.metrics||{}, t=info.training_info||{}, d=t.class_distribution||{};
 return `<div class="grid stats-grid">${stat("Total Data",t.total_data?fmt(t.total_data):"—",t.total_data?"Data saat training":"Belum ada dataset")}${stat("Data Spam",d.spam?fmt(d.spam):"—","Label spam")}${stat("Data Ham",d.ham?fmt(d.ham):"—","Label ham")}${stat("Akurasi",m.accuracy!=null?pct(m.accuracy):"—",info.trained?"Model sudah dilatih":"Belum ada model")}</div>
 <div class="grid content-grid">${card("Status Model",`<div class="model-status"><strong>Support Vector Machine (LinearSVC)</strong><span class="status-badge">${info.trained?"Sudah dilatih":"Belum dilatih"}</span></div><p class="muted">Ekstraksi fitur: TF-IDF unigram + bigram.</p><div class="metric-grid">${metric("Precision",m.precision)}${metric("Recall",m.recall)}${metric("F1-Score",m.f1_score)}</div>`)}${card("Distribusi Dataset",`<div class="distribution-row"><span>Spam</span><strong>${d.spam?fmt(d.spam):"—"}</strong></div><div class="distribution-row"><span>Ham</span><strong>${d.ham?fmt(d.ham):"—"}</strong></div><p class="muted">${t.total_data?`Total ${fmt(t.total_data)} data digunakan pada training terakhir.`:"Unggah dataset pada menu Dataset, lalu latih model."}</p>`)}</div>
 <div class="grid quick-grid"><a class="quick-link" href="#dataset"><strong>Kelola Dataset</strong><small>Unggah dan periksa CSV</small></a><a class="quick-link" href="#training"><strong>Training Model</strong><small>Latih TF-IDF + SVM</small></a><a class="quick-link" href="#detection"><strong>Deteksi Spam</strong><small>Uji pesan baru</small></a></div>`;
}
function stat(label,value,note){return `<article class="card stat-card"><div class="stat-top">${label}</div><div class="stat-value">${value}</div><div class="stat-note">${note}</div></article>`}
function metric(label,value){return `<div class="metric-box"><span>${label}</span><strong>${value==null?"—":pct(value)}</strong></div>`}
function renderDataset(){return `${card("Unggah Dataset CSV",`<form id="datasetForm" class="stack">${field("File dataset (.csv)",`<input type="file" id="datasetFile" accept=".csv,text/csv" required>`)}<p class="muted">Dataset contoh yang disertakan: Dataset/spam_email_dataset.csv. Kolom teksnya <b>Message</b> dan labelnya <b>Spam/Ham</b>.</p>${button("Periksa Dataset","previewBtn")}</form><div id="datasetResult" class="result-area"></div>`,"Unggah file untuk melihat nama kolom, jumlah baris, distribusi label, dan contoh data.")}`}
function renderPreprocess(){return card("Uji Preprocessing",`<form id="preprocessForm" class="stack">${field("Masukkan teks",`<textarea id="preprocessText" rows="5" placeholder="Ketik atau tempel pesan di sini..." required></textarea>`)}${button("Proses Teks","preprocessBtn")}</form><div id="preprocessResult" class="result-area"></div>`,"Melihat hasil case folding, cleaning, tokenisasi, stopword removal, dan stemming dalam satu hasil teks akhir.")}
function renderTraining() {
  const body = [
    '<form id="trainingForm" class="stack">',
    field("Dataset CSV", '<input type="file" id="trainingFile" accept=".csv,text/csv" required>'),
    '<div class="grid form-grid">',
    field("Kolom teks", '<input id="textColumn" value="Message" required>'),
    field("Kolom label", '<input id="labelColumn" value="Spam/Ham" required>'),
    '</div><div class="grid form-grid">',
    field("Test size (0.1–0.4)", '<input id="testSize" type="number" min="0.1" max="0.4" step="0.05" value="0.2" required>'),
    field("Random state", '<input id="randomState" type="number" value="42" required>'),
    '</div><p class="muted">Model dilatih dari data training dan dievaluasi pada data testing. Dataset besar dapat membutuhkan waktu beberapa menit.</p>',
    button("Mulai Training SVM", "trainBtn"),
    '</form><div id="trainingResult" class="result-area"></div>'
  ].join("");
  return card("Konfigurasi Training", body, "Pilih kolom sesuai header CSV. Untuk dataset bawaan gunakan Message dan Spam/Ham.");
}
function renderDetection() {
  const body = [
    '<form id="detectionForm" class="stack">',
    field("Pesan yang akan diperiksa", '<textarea id="detectionText" rows="5" placeholder="Masukkan isi pesan..." required></textarea>'),
    button("Deteksi Pesan", "detectBtn"),
    '</form><div id="detectionResult" class="result-area"></div><hr>',
    '<form id="batchForm" class="stack">',
    field("Deteksi banyak pesan (satu pesan per baris)", '<textarea id="batchText" rows="5" placeholder="Pesan pertama&#10;Pesan kedua&#10;Pesan ketiga"></textarea>'),
    button("Deteksi Batch", "batchBtn"),
    '</form><div id="batchResult" class="result-area"></div>'
  ].join("");
  return card("Klasifikasi Pesan", body, "Model harus dilatih terlebih dahulu sebelum prediksi dapat dilakukan.");
}
function renderSummary() {
  const body = [
    '<form id="summaryForm" class="stack">',
    field("Teks yang akan diringkas", '<textarea id="summaryText" rows="9" placeholder="Tempel artikel atau teks panjang di sini..." required></textarea>'),
    '<div class="grid form-grid">',
    field("Rasio ringkasan", '<select id="summaryRatio"><option value="0.2">20%</option><option value="0.3" selected>30%</option><option value="0.5">50%</option></select>'),
    field("Maksimal kalimat", '<select id="maxSentences"><option>3</option><option selected>5</option><option>8</option><option>10</option></select>'),
    '</div>',
    button("Buat Ringkasan", "summaryBtn"),
    '</form><div id="summaryResult" class="result-area"></div>'
  ].join("");
  return card("Extractive Text Summarization", body, "Sistem memilih kalimat dengan skor TF-IDF tertinggi dan mempertahankan urutan kalimat asli.");
}
function renderEvaluation(info={}) {
  const m = info.metrics;
  if (!m) {
    return card("Evaluasi Model", '<div class="empty-state">Belum ada hasil evaluasi. Silakan lakukan training model terlebih dahulu.</div>');
  }
  const cm = m.confusion_matrix || {};
  const matrix = cm.matrix || [[0, 0], [0, 0]];
  const body = '<div class="grid metric-grid">' +
    metric("Accuracy", m.accuracy) +
    metric("Precision", m.precision) +
    metric("Recall", m.recall) +
    metric("F1-Score", m.f1_score) +
    '</div><h3>Confusion Matrix</h3><table class="data-table"><thead><tr><th>Aktual / Prediksi</th><th>Ham</th><th>Spam</th></tr></thead><tbody>' +
    '<tr><th>Ham</th><td>' + (matrix[0]?.[0] ?? 0) + '</td><td>' + (matrix[0]?.[1] ?? 0) + '</td></tr>' +
    '<tr><th>Spam</th><td>' + (matrix[1]?.[0] ?? 0) + '</td><td>' + (matrix[1]?.[1] ?? 0) + '</td></tr>' +
    '</tbody></table><p class="muted">Positif (positive class) pada Precision, Recall, dan F1-Score adalah kelas spam.</p>';
  return card("Metrik Evaluasi", body);
}
function renderHistory() {
  if (!historyItems.length) {
    return card("Riwayat Analisis", '<div class="empty-state">Belum ada aktivitas analisis pada browser ini.</div>');
  }
  const rows = historyItems.map(item =>
    "<tr><td>" + esc(item.at) + "</td><td>" + esc(item.type) + "</td><td>" +
    esc(item.input) + "</td><td>" + esc(item.result) + "</td></tr>"
  ).join("");
  const body = '<div class="table-wrap"><table class="data-table"><thead><tr>' +
    '<th>Waktu</th><th>Jenis</th><th>Input</th><th>Hasil</th></tr></thead><tbody>' +
    rows +
    '</tbody></table></div><button class="button button-secondary" id="clearHistory">Hapus Riwayat</button>';
  return card("Riwayat Analisis", body, "Riwayat disimpan secara lokal di browser ini.");
}
async function renderPage(page) {
  currentPage = pageInfo[page] ? page : "dashboard";
  const [title, subtitle] = pageInfo[currentPage];
  document.querySelector("#pageTitle").textContent = title;
  document.querySelector("#pageSubtitle").textContent = subtitle;
  document.querySelector("#breadcrumbCurrent").textContent = title;
  document.querySelectorAll(".nav-link").forEach(link =>
    link.classList.toggle("active", link.dataset.page === currentPage)
  );
  pageView.innerHTML = '<div class="loading">Memuat halaman...</div>';
  try {
    const info = await api.modelInfo();
    const renderers = {
      dashboard: () => renderDashboard(info),
      dataset: renderDataset,
      preprocessing: renderPreprocess,
      training: renderTraining,
      detection: renderDetection,
      summarization: renderSummary,
      evaluation: () => renderEvaluation(info),
      history: renderHistory
    };
    pageView.innerHTML = renderers[currentPage]();
  } catch (error) {
    const renderers = {
      dashboard: () => renderDashboard({}),
      dataset: renderDataset,
      preprocessing: renderPreprocess,
      training: renderTraining,
      detection: renderDetection,
      summarization: renderSummary,
      evaluation: () => renderEvaluation({}),
      history: renderHistory
    };
    pageView.innerHTML = renderers[currentPage]();
  }
  document.querySelector("#sidebar").classList.remove("open");
}
async function checkServer(){const dot=document.querySelector("#serverDot"),label=document.querySelector("#serverLabel");try{await api.health();dot.className="status-dot online";label.textContent="Server aktif";return true;}catch{dot.className="status-dot offline";label.textContent="Server tidak aktif";return false;}}
function showResult(id,html){document.querySelector(id).innerHTML=html;}
function resultTable(rows) {
  if (!rows.length) return "";
  const headers = Object.keys(rows[0]).map(key => "<th>" + esc(key) + "</th>").join("");
  const body = rows.map(row =>
    "<tr>" + Object.values(row).map(value =>
      "<td>" + esc(String(value).slice(0, 180)) + "</td>"
    ).join("") + "</tr>"
  ).join("");
  return '<div class="table-wrap"><table class="data-table"><thead><tr>' +
    headers + '</tr></thead><tbody>' + body + '</tbody></table></div>';
}
pageView.addEventListener("click", async event => {
  const id = event.target.id;
  if (id === "previewBtn") {
    event.preventDefault();
    const file = document.querySelector("#datasetFile").files[0];
    if (!file) return showToast("Pilih file CSV terlebih dahulu.", "error");
    selectedFile = file;
    try {
      preview = await api.previewDataset(file);
      const labelGuess = preview.columns.find(column => /label|spam|class|category/i.test(column)) || "";
      const textGuess = preview.columns.find(column => /message|text|body|content/i.test(column)) || "";
      const html = '<div class="success-panel"><b>Dataset berhasil dibaca</b><p>' +
        esc(preview.filename) + ' · ' + fmt(preview.row_count) + ' baris</p><p>Kolom: ' +
        preview.columns.map(esc).join(", ") + '</p><p>Perkiraan kolom teks: <b>' +
        esc(textGuess || "pilih manual") + '</b> · label: <b>' +
        esc(labelGuess || "pilih manual") +
        '</b></p></div>' + resultTable(preview.sample) +
        '<p class="muted">Untuk melatih model, buka menu Training Model dan unggah file yang sama. Isi kolom teks dan label sesuai header CSV.</p>';
      showResult("#datasetResult", html);
      showToast("Dataset berhasil dibaca.", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  }
  if (id === "preprocessBtn") {
    event.preventDefault();
    const text = document.querySelector("#preprocessText").value.trim();
    try {
      const result = await api.preprocess(text);
      showResult("#preprocessResult", '<h3>Hasil Preprocessing</h3><pre class="output-text">' +
        esc(result.processed) + '</pre>');
      remember("Preprocessing", text, result.processed);
    } catch (err) {
      showToast(err.message, "error");
    }
  }
  if (id === "detectBtn") {
    event.preventDefault();
    const text = document.querySelector("#detectionText").value.trim();
    try {
      const result = await api.predict(text);
      const label = result.prediction.toUpperCase();
      const description = result.is_spam
        ? "Pesan terindikasi sebagai spam."
        : "Pesan terklasifikasi sebagai ham (bukan spam).";
      showResult("#detectionResult", '<div class="prediction ' +
        (result.is_spam ? "spam" : "ham") + '"><strong>' + label +
        '</strong><p>' + description +
        '</p></div><h3>Teks setelah preprocessing</h3><pre class="output-text">' +
        esc(result.processed_text) + '</pre>');
      remember("Deteksi Spam", text, label);
    } catch (err) {
      showToast(err.message, "error");
    }
  }
  if (id === "batchBtn") {
    event.preventDefault();
    const texts = document.querySelector("#batchText").value.split(/\r?\n/).map(text => text.trim()).filter(Boolean);
    if (!texts.length) return showToast("Masukkan minimal satu pesan.", "error");
    try {
      const result = await api.predictBatch(texts);
      const rows = result.results.map(item => ({
        Pesan: item.text,
        Prediksi: item.prediction.toUpperCase()
      }));
      showResult("#batchResult", '<h3>Hasil ' + result.count +
        ' pesan</h3>' + resultTable(rows));
      remember("Deteksi Batch", texts.length + " pesan", result.count + " diproses");
    } catch (err) {
      showToast(err.message, "error");
    }
  }
  if (id === "summaryBtn") {
    event.preventDefault();
    const text = document.querySelector("#summaryText").value.trim();
    try {
      const result = await api.summarize(
        text,
        Number(document.querySelector("#summaryRatio").value),
        Number(document.querySelector("#maxSentences").value)
      );
      const sentenceCount = result.summary_sentences ?? result.sentences?.length ?? 0;
      showResult("#summaryResult", '<h3>Hasil Ringkasan</h3><div class="output-text">' +
        esc(result.summary) + '</div><p class="muted">' + sentenceCount + ' dari ' +
        result.total_sentences + ' kalimat.</p>');
      remember("Ringkasan Teks", text, result.summary);
    } catch (err) {
      showToast(err.message, "error");
    }
  }
  if (id === "clearHistory") {
    historyItems = [];
    localStorage.removeItem("textguard-history");
    renderPage("history");
  }
});

pageView.addEventListener("submit", async event => {
  if (event.target.id !== "trainingForm") return;
  event.preventDefault();
  const file = document.querySelector("#trainingFile").files[0];
  if (!file) return showToast("Pilih dataset CSV.", "error");
  const button = document.querySelector("#trainBtn");
  button.disabled = true;
  button.textContent = "Training berjalan, mohon tunggu...";
  showResult("#trainingResult", '<div class="loading">Sedang melakukan preprocessing, TF-IDF, training SVM, dan evaluasi. Dataset besar dapat membutuhkan beberapa menit.</div>');
  try {
    const result = await api.train(
      file,
      document.querySelector("#textColumn").value.trim(),
      document.querySelector("#labelColumn").value.trim(),
      Number(document.querySelector("#testSize").value),
      Number(document.querySelector("#randomState").value)
    );
    lastMetrics = result.metrics;
    const metrics = result.metrics;
    const trainingInfo = result.training_info;
    const confusion = metrics.confusion_matrix.matrix;
    const matrixRows = [
      { Aktual: "Ham", Prediksi_Ham: confusion[0][0], Prediksi_Spam: confusion[0][1] },
      { Aktual: "Spam", Prediksi_Ham: confusion[1][0], Prediksi_Spam: confusion[1][1] }
    ];
    const html = '<div class="success-panel"><b>' + esc(result.message) +
      '</b><p>Total data: ' + fmt(trainingInfo.total_data) + ' · Training: ' +
      fmt(trainingInfo.train_data) + ' · Testing: ' + fmt(trainingInfo.test_data) +
      '</p></div><div class="grid metric-grid">' +
      metric("Accuracy", metrics.accuracy) +
      metric("Precision", metrics.precision) +
      metric("Recall", metrics.recall) +
      metric("F1-Score", metrics.f1_score) +
      '</div><h3>Confusion Matrix</h3>' + resultTable(matrixRows);
    showResult("#trainingResult", html);
    remember("Training Model", file.name, "Accuracy " + pct(metrics.accuracy));
    showToast("Training model berhasil.", "success");
  } catch (err) {
    showResult("#trainingResult", '<div class="error-panel">' + esc(err.message) + '</div>');
    showToast(err.message, "error");
  } finally {
    button.disabled = false;
    button.textContent = "Mulai Training SVM";
  }
});
document.querySelectorAll(".nav-link").forEach(a=>a.addEventListener("click",()=>renderPage(a.dataset.page)));
document.querySelector("#pageView").addEventListener("click",e=>{const a=e.target.closest('a[href^="#"]');if(a)renderPage(a.getAttribute("href").slice(1));});
document.querySelector("#refreshButton").addEventListener("click",async()=>{const ok=await checkServer();showToast(ok?"Koneksi backend berhasil.":"Backend tidak dapat dihubungi.",ok?"success":"error");if(currentPage==="dashboard"||currentPage==="evaluation")renderPage(currentPage);});
document.querySelector("#mobileMenu").addEventListener("click",()=>document.querySelector("#sidebar").classList.toggle("open"));
document.querySelector("#todayLabel").textContent=new Intl.DateTimeFormat("id-ID",{weekday:"short",day:"numeric",month:"short",year:"numeric"}).format(new Date());
window.addEventListener("hashchange",()=>renderPage(location.hash.slice(1)||"dashboard"));
renderPage(location.hash.slice(1)||"dashboard");checkServer();