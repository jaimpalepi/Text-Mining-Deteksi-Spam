import { api } from "./services/api.js?v=training-progress-v1";
import { showToast } from "./components/toast.js";

const pageInfo = {
  dataset: ["Dataset", "Unggah dataset, pilih kolom, lalu mulai training."],
  preprocessing: ["Preprocessing", "Bandingkan teks awal dengan hasil preprocessing."],
  training: ["Training Model", "Lihat dataset dan pembagian data 80:20."],
  evaluation: ["Evaluasi Model", "Tinjau metrik dan contoh alasan prediksi model."],
  detection: ["Deteksi Spam", "Periksa pesan menggunakan model yang sudah dilatih."]
};
const FEATURE_METHOD_LABELS = {
  tfidf: "TF-IDF + LinearSVC",
  word2vec: "Word2Vec + LinearSVC",
  fasttext: "FastText + LinearSVC"
};
const FEATURE_METHOD_ORDER = ["tfidf", "word2vec", "fasttext"];
const pageView = document.querySelector("#pageView");
const DATASET_SESSION_KEY = "textguard-current-dataset";
const DATASET_LIST_SESSION_KEY = "textguard-uploaded-datasets";
const esc = value => String(value ?? "").replace(/[&<>"']/g, character => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
}[character]));
const fmt = value => Number(value ?? 0).toLocaleString("id-ID");
const pct = value => `${(Number(value || 0) * 100).toFixed(2)}%`;
let currentDataset = readCurrentDataset();
let uploadedDatasets = readUploadedDatasets();
let activePage = "dataset";
let evaluationInfo = {};
let evaluationMethod = "";
let evaluationExampleCategory = "incorrect";

function readCurrentDataset() {
  try {
    return JSON.parse(sessionStorage.getItem(DATASET_SESSION_KEY) || "null");
  } catch {
    return null;
  }
}

function readUploadedDatasets() {
  try {
    const datasets = JSON.parse(sessionStorage.getItem(DATASET_LIST_SESSION_KEY) || "[]");
    return Array.isArray(datasets)
      ? datasets.filter(dataset => dataset?.dataset_id && Array.isArray(dataset.columns))
      : [];
  } catch {
    return [];
  }
}

function saveUploadedDatasets(datasets) {
  uploadedDatasets = datasets;
  try {
    sessionStorage.setItem(DATASET_LIST_SESSION_KEY, JSON.stringify(datasets));
  } catch (error) {
    showToast("Daftar dataset hanya tersedia selama tab ini terbuka.", "error");
  }
}

if (currentDataset?.dataset_id &&
    !uploadedDatasets.some(dataset => dataset.dataset_id === currentDataset.dataset_id)) {
  uploadedDatasets.push(currentDataset);
  saveUploadedDatasets(uploadedDatasets);
}

function saveCurrentDataset(dataset) {
  currentDataset = dataset;
  try {
    if (dataset) {
      sessionStorage.setItem(DATASET_SESSION_KEY, JSON.stringify(dataset));
    } else {
      sessionStorage.removeItem(DATASET_SESSION_KEY);
    }
  } catch (error) {
    showToast("Dataset siap dipakai pada tab ini, tetapi tidak dapat disimpan untuk pemuatan ulang.", "error");
  }
}

function card(title, body, subtitle = "") {
  return '<section class="card"><div class="card-heading"><div><h2>' + esc(title) + '</h2>' +
    (subtitle ? '<p>' + esc(subtitle) + '</p>' : "") +
    '</div></div>' + body + '</section>';
}

function field(label, html) {
  return '<label class="field"><span>' + esc(label) + '</span>' + html + '</label>';
}

function button(label, id, type = "submit", style = "button-primary") {
  return '<button class="button ' + esc(style) + '" type="' + esc(type) + '" id="' + esc(id) + '">' +
    esc(label) + '</button>';
}

function resultTable(rows) {
  if (!rows.length) return '<div class="empty-state">Tidak ada data untuk ditampilkan.</div>';
  const headers = Object.keys(rows[0]).map(key => '<th>' + esc(key) + '</th>').join("");
  const body = rows.map(row =>
    '<tr>' + Object.values(row).map(value => '<td>' + esc(value) + '</td>').join("") + '</tr>'
  ).join("");
  return '<div class="table-wrap"><table class="data-table"><thead><tr>' + headers +
    '</tr></thead><tbody>' + body + '</tbody></table></div>';
}

function renderDataset(info = {}) {
  const uploadForm = '<div class="stack">' +
    field("File dataset (.csv)", '<input type="file" id="datasetFiles" accept=".csv,text/csv" multiple>') +
    '<p class="muted">Pilih satu atau beberapa file CSV untuk diunggah. Setelah itu pilih dataset yang ingin digunakan.</p>' +
    button("Upload Dataset", "uploadDatasetBtn", "button") +
    '</div><div id="datasetResult" class="result-area"></div>';
  const datasetOptions = uploadedDatasets.map(dataset =>
    '<option value="' + esc(dataset.dataset_id) + '"' +
    (currentDataset?.dataset_id === dataset.dataset_id ? " selected" : "") + '>' +
    esc(dataset.filename) + ' · ' + fmt(dataset.row_count) + ' baris</option>'
  ).join("");
  const selector = uploadedDatasets.length
    ? '<div class="stack">' + field("Dataset yang akan digunakan",
      '<select id="datasetSelect" required><option value=""' +
      (!currentDataset ? " selected" : "") +
      ' disabled>Pilih dataset yang sudah diunggah</option>' + datasetOptions +
      '</select>') + '</div>'
    : '<div class="empty-state">Belum ada dataset yang diunggah. Upload CSV terlebih dahulu.</div>';

  let selectedView = "";
  if (currentDataset) {
    const trainingInfo = info.training_info?.dataset_id === currentDataset.dataset_id
      ? info.training_info
      : null;
    const rawSample = currentDataset.raw_sample ||
      (currentDataset.processed_sample || []).map(item => ({
        "Teks": item.original_text,
        "Label": item.label
      }));
    const previewColumns = currentDataset.preview_columns?.length
      ? currentDataset.preview_columns
      : currentDataset.columns.slice(0, 12);
    const displayedColumns = [...new Set([
      ...previewColumns,
      currentDataset.text_column,
      currentDataset.label_column
    ].filter(Boolean))];
    const sampleRows = currentDataset.raw_sample
      ? rawSample.map(row => Object.fromEntries(
        displayedColumns
          .filter(column => Object.prototype.hasOwnProperty.call(row, column))
          .map(column => [column, row[column]])
      ))
      : rawSample;
    const sampleTable = sampleRows.length
      ? resultTable(sampleRows)
      : '<div class="empty-state">Pratinjau baris dataset tidak tersedia.</div>';
    const previewTruncated = currentDataset.preview_columns_truncated ??
      displayedColumns.length < currentDataset.columns.length;
    const previewNote = previewTruncated
      ? '<p class="muted">Pratinjau menampilkan ' + fmt(displayedColumns.length) +
        ' dari ' + fmt(currentDataset.columns.length) + ' kolom agar tetap ringan.</p>'
      : "";
    const trainingStatus = trainingInfo
      ? '<div class="success-panel"><b>Dataset dan model siap digunakan.</b><br>' +
        fmt(trainingInfo.total_data) + ' data valid · pembagian training ' +
        pct(trainingInfo.train_percentage) + ' / testing ' +
        pct(trainingInfo.test_percentage) + ' · metode: ' +
        esc(FEATURE_METHOD_LABELS[trainingInfo.feature_method] || trainingInfo.feature_method) +
        '.</div>'
      : "";
    const featureMethod = currentDataset.feature_method || "tfidf";
    const methodSelector = field("Metode training",
      '<select id="featureMethodSelect">' +
      '<option value="tfidf"' + (featureMethod === "tfidf" ? " selected" : "") +
      '>TF-IDF + LinearSVC (paling cepat)</option>' +
      '<option value="word2vec"' + (featureMethod === "word2vec" ? " selected" : "") +
      '>Word2Vec + LinearSVC</option>' +
      '<option value="fasttext"' + (featureMethod === "fasttext" ? " selected" : "") +
      '>FastText + LinearSVC</option>' +
      '</select>');
    const actions = '<div class="grid form-grid">' +
      button(trainingInfo ? "Latih Ulang dengan Metode Ini" : "Mulai Training",
        "startTrainingBtn", "button") +
      button("Hapus Dataset Ini", "changeDatasetBtn", "button", "button-secondary") +
      '</div>';
    selectedView = '<section class="stack"><div class="dataset-active"><span>Dataset terpilih</span><strong>' +
      esc(currentDataset.filename) + '</strong><small>' + fmt(currentDataset.row_count) +
      ' baris · ' + currentDataset.columns.length + ' kolom' +
      (currentDataset.text_column ? ' · teks: ' + esc(currentDataset.text_column) : "") +
      (currentDataset.label_column ? ' · label: ' + esc(currentDataset.label_column) : "") +
      '</small></div><h3>Pratinjau Dataset</h3>' + previewNote + sampleTable +
      methodSelector +
      '<p class="muted">Pilih satu metode saja. TF-IDF biasanya paling cepat; Word2Vec dan FastText perlu waktu tambahan untuk melatih embedding.</p>' +
      trainingStatus + actions + '</section>';
  }

  return card("Upload dan Pilih Dataset",
    uploadForm + selector + selectedView,
    "Unggah CSV, pilih dataset yang akan digunakan, periksa pratinjau, lalu mulai training.");
}

function renderPreprocessing() {
  if (!currentDataset) {
    return card("Data Preprocessing", '<div class="empty-state">Unggah dataset terlebih dahulu pada halaman Dataset.</div>');
  }
  const rows = (currentDataset.processed_sample || []).map(item =>
    '<tr><td><pre class="sample-text">' + esc(item.original_text) +
    (item.text_truncated ? "\n[teks dipotong]" : "") + '</pre></td><td><pre class="sample-text">' +
    esc(item.processed_text) +     '</pre></td><td>' + esc(displayLabel(String(item.label).trim().toLowerCase())) + '</td></tr>'
  ).join("");
  const table = rows
    ? '<div class="table-wrap"><table class="data-table preprocessing-table"><thead><tr>' +
      '<th>Data Awal</th><th>Setelah Preprocessing</th><th>Label Dataset</th>' +
      '</tr></thead><tbody>' + rows + '</tbody></table></div>'
    : '<div class="empty-state">Pilih kolom teks dan label di halaman Dataset, lalu mulai training untuk melihat sampel preprocessing.</div>';
  const body = '<div class="success-panel"><b>' + esc(currentDataset.filename) +
    '</b> · Menampilkan maksimal 8 baris sampel dari ' + fmt(currentDataset.row_count) +
    ' baris.</div>' + table +
    '<p class="muted">Preprocessing mencakup case folding, pembersihan, tokenisasi, stopword removal, dan stemming sesuai bahasa dataset.</p>';
  return card("Data Sebelum dan Sesudah Preprocessing", body);
}

function renderTraining(info = {}) {
  if (!currentDataset) {
    return card("Training Model", '<div class="empty-state">Pilih dataset pada halaman Dataset terlebih dahulu.</div>');
  }
  const trainingInfo = info.training_info?.dataset_id === currentDataset.dataset_id
    ? info.training_info
    : null;
  const splitDetails = trainingInfo
    ? '<p class="muted">Dari ' + fmt(trainingInfo.total_data) + ' data valid: ' +
      fmt(trainingInfo.train_data) + ' data pelatihan dan ' + fmt(trainingInfo.test_data) +
      ' data pengujian.</p>'
    : '<p class="muted">Jumlah baris akhir dapat berkurang jika ada teks kosong atau label yang tidak dikenali.</p>';
  const split = '<div class="grid split-grid">' +
    '<article class="split-card"><strong>80%</strong><span>Data pelatihan</span></article>' +
    '<article class="split-card"><strong>20%</strong><span>Data pengujian</span></article></div>';
  const comparisonRows = Object.entries(info.comparison_results || {}).map(([method, item]) => ({
    "Metode": FEATURE_METHOD_LABELS[method] || method,
    "Akurasi": pct(item.metrics.accuracy),
    "Precision": pct(item.metrics.precision),
    "Recall": pct(item.metrics.recall),
    "F1-score": pct(item.metrics.f1_score)
  }));
  const comparison = comparisonRows.length
    ? card("Perbandingan Metode Ekstraksi Fitur", resultTable(comparisonRows),
      "Setiap metode menggunakan LinearSVC sebagai classifier. Perbandingan memakai pembagian data yang sama.")
    : "";
  const body = '<div class="success-panel"><b>Dataset:</b> ' + esc(currentDataset.filename) +
    '<br><b>Kolom teks:</b> ' + esc(currentDataset.text_column) +
    ' · <b>Kolom label:</b> ' + esc(currentDataset.label_column) +
    '<br><b>Total baris CSV:</b> ' + fmt(currentDataset.row_count) + '</div>' +
    split + splitDetails +
    '<p class="muted">Pembagian dilakukan secara stratified agar proporsi spam dan tidak spam tetap terjaga. Random state 42 dipakai agar hasil pembagian dapat diulang.</p>' +
    (trainingInfo
      ? '<div class="success-panel"><b>Training selesai.</b> Hasil metrik dan sampel evaluasi tersedia pada halaman Evaluasi Model.</div>'
      : '<div class="empty-state">Training belum dijalankan. Kembali ke halaman Dataset dan tekan Mulai Training.</div>');
  return card("Dataset dan Pembagian Data", body) + comparison;
}

function displayLabel(label) {
  const normalized = String(label ?? "").trim().toLowerCase();
  if (["spam", "1", "yes"].includes(normalized)) return "Spam";
  if (["ham", "not spam", "non-spam", "nonspam", "0", "no"].includes(normalized)) {
    return "Tidak Spam";
  }
  return normalized ? String(label) : "Label tidak tersedia";
}

function renderEvaluationExamples(samples) {
  const categoryOptions = [
    ["incorrect", "Prediksi Salah"],
    ["spam", "Diprediksi Spam"],
    ["ham", "Diprediksi Tidak Spam"]
  ].map(([value, label]) =>
    '<option value="' + esc(value) + '"' +
    (value === evaluationExampleCategory ? " selected" : "") + '>' +
    esc(label) + '</option>'
  ).join("");
  const categorySelector = field(
    "Kategori hasil prediksi",
    '<select id="evaluationExampleCategory">' + categoryOptions + '</select>'
  );
  const examples = evaluationExampleCategory === "incorrect"
    ? [...(samples.spam || []), ...(samples.ham || [])]
      .filter(item => !item.correct)
      .slice(0, 50)
    : (samples[evaluationExampleCategory] || []).filter(item => item.correct);
  const rows = examples.map(item => ({
    "Data uji": item.text + (item.text_truncated ? " … [teks dipotong]" : ""),
    "Label sebenarnya": displayLabel(item.actual_label),
    "Hasil model": item.correct ? "Benar" : "Salah",
    "Alasan model": item.reason
  }));
  const table = rows.length
    ? resultTable(rows)
    : '<div class="empty-state">Tidak ada contoh prediksi salah pada hasil evaluasi ini.</div>';
  return card("Contoh Hasil Prediksi", categorySelector + table,
    "Maksimal 50 contoh. Alasan menggunakan kata/frasa yang paling mendukung keputusan model.");
}

function renderEvaluation(info = {}) {
  if (!currentDataset || info.training_info?.dataset_id !== currentDataset.dataset_id) {
    return card("Hasil Evaluasi", '<div class="empty-state">Belum ada hasil evaluasi untuk dataset aktif. Jalankan Mulai Training pada halaman Dataset terlebih dahulu.</div>');
  }
  if (!info.metrics) {
    return card("Hasil Evaluasi", '<div class="empty-state">Belum ada hasil. Unggah dataset dan jalankan training terlebih dahulu.</div>');
  }
  const comparison = info.comparison_results || {};
  const availableMethods = FEATURE_METHOD_ORDER.filter(method =>
    Object.prototype.hasOwnProperty.call(comparison, method)
  );
  if (!evaluationMethod || !availableMethods.includes(evaluationMethod)) {
    evaluationMethod = info.training_info?.feature_method ||
      availableMethods[0] || "tfidf";
  }
  const selected = comparison[evaluationMethod] || {
    metrics: info.metrics,
    training_info: info.training_info,
    evaluation_samples: info.evaluation_samples
  };
  const metrics = selected.metrics;
  const matrix = metrics.confusion_matrix?.matrix || [[0, 0], [0, 0]];
  const metricCards = '<div class="grid metric-grid">' +
    '<article class="metric-box"><span>Accuracy</span><strong>' + pct(metrics.accuracy) + '</strong></article>' +
    '<article class="metric-box"><span>Precision</span><strong>' + pct(metrics.precision) + '</strong></article>' +
    '<article class="metric-box"><span>Recall</span><strong>' + pct(metrics.recall) + '</strong></article>' +
    '<article class="metric-box"><span>F1-Score</span><strong>' + pct(metrics.f1_score) + '</strong></article></div>';
  const confusion = '<h3>Confusion Matrix</h3><div class="table-wrap"><table class="data-table">' +
    '<thead><tr><th>Aktual / Prediksi</th><th>Tidak Spam</th><th>Spam</th></tr></thead><tbody>' +
    '<tr><th>Tidak Spam</th><td>' + matrix[0][0] + '</td><td>' + matrix[0][1] + '</td></tr>' +
    '<tr><th>Spam</th><td>' + matrix[1][0] + '</td><td>' + matrix[1][1] + '</td></tr>' +
    '</tbody></table></div>';
  const methodOptions = availableMethods.map(method =>
    '<option value="' + esc(method) + '"' +
    (method === evaluationMethod ? " selected" : "") + '>' +
    esc(FEATURE_METHOD_LABELS[method]) + '</option>'
  ).join("");
  const methodSelector = availableMethods.length
    ? field("Metode hasil evaluasi", '<select id="evaluationMethod">' +
      methodOptions + '</select>')
    : "";
  const infoBody = methodSelector + metricCards + confusion +
    '<p class="muted">Metrik dihitung dari seluruh data uji. Contoh di bawah dikelompokkan berdasarkan hasil prediksi; kata/frasa adalah sinyal model, bukan alasan sebab-akibat yang pasti.</p>';
  const samples = selected.evaluation_samples ||
    (evaluationMethod === info.training_info?.feature_method
      ? info.evaluation_samples
      : null);
  const sampleSections = samples
    ? renderEvaluationExamples(samples)
    : '<div class="empty-state">Contoh prediksi belum tersimpan. Jalankan training ulang untuk melihat alasan berbasis kata/frasa.</div>';
  return card("Metrik Evaluasi Model", infoBody) + sampleSections;
}

function renderDetection(info = {}) {
  if (!currentDataset || info.training_info?.dataset_id !== currentDataset.dataset_id) {
    return card("Deteksi Spam", '<div class="empty-state">Proses dataset dan training model terlebih dahulu pada halaman Dataset.</div>');
  }
  const body = '<form id="detectionForm" class="stack">' +
    field("Pesan yang akan diperiksa", '<textarea id="detectionText" rows="5" placeholder="Masukkan isi pesan..." required></textarea>') +
    button("Deteksi Pesan", "detectBtn") +
    '</form><div id="detectionResult" class="result-area"></div><hr>' +
    '<form id="batchForm" class="stack">' +
    field("Deteksi banyak pesan (satu pesan per baris)", '<textarea id="batchText" rows="5" placeholder="Pesan pertama&#10;Pesan kedua&#10;Pesan ketiga" required></textarea>') +
    button("Deteksi Batch", "batchBtn") +
    '</form><div id="batchResult" class="result-area"></div>';
  return card("Klasifikasi Pesan", body,
    "Latih model terlebih dahulu. Kelas bukan spam ditampilkan sebagai Tidak Spam.");
}

async function renderPage(page) {
  const currentPage = pageInfo[page] ? page : "dataset";
  activePage = currentPage;
  const [title, subtitle] = pageInfo[currentPage];
  document.querySelector("#pageTitle").textContent = title;
  document.querySelector("#pageSubtitle").textContent = subtitle;
  document.querySelector("#breadcrumbCurrent").textContent = title;
  document.querySelectorAll(".nav-link").forEach(link =>
    link.classList.toggle("active", link.dataset.page === currentPage)
  );
  pageView.innerHTML = '<div class="loading">Memuat halaman...</div>';
  let info = {};
  try {
    info = await api.modelInfo();
  } catch (error) {
    showToast(error.message, "error");
  }
  evaluationInfo = info;
  const renderers = {
    dataset: () => renderDataset(info),
    preprocessing: renderPreprocessing,
    training: () => renderTraining(info),
    evaluation: () => renderEvaluation(info),
    detection: () => renderDetection(info)
  };
  pageView.innerHTML = renderers[currentPage]();
  document.querySelector("#sidebar").classList.remove("open");
}

async function checkServer() {
  const dot = document.querySelector("#serverDot");
  const label = document.querySelector("#serverLabel");
  try {
    await api.health();
    dot.className = "status-dot online";
    label.textContent = "Server aktif";
    return true;
  } catch {
    dot.className = "status-dot offline";
    label.textContent = "Server tidak aktif";
    return false;
  }
}

function showResult(selector, html) {
  const target = document.querySelector(selector);
  if (target) target.innerHTML = html;
}

function renderPrediction(result) {
  const isSpam = result.prediction === "spam";
  const label = isSpam ? "SPAM" : "TIDAK SPAM";
  const reason = (result.reason_terms || []).length
    ? "Kata/frasa yang mendukung prediksi: " + result.reason_terms.join(", ") + "."
    : "Prediksi berdasarkan pola keseluruhan yang dipelajari model.";
  return '<div class="prediction ' + (isSpam ? "spam" : "ham") + '">' +
    '<strong>' + label + '</strong><p>' + reason + '</p></div>' +
    '<h3>Teks setelah preprocessing</h3><pre class="output-text">' +
    esc(result.processed_text) + '</pre>';
}

function createProgressId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)))
    .map(byte => byte.toString(16).padStart(2, "0"))
    .join("");
}

function trainingProgressMarkup(progress) {
  const percentage = Math.max(0, Math.min(100, Number(progress.progress) || 0));
  const stateLabel = progress.status === "completed" ? "Selesai" :
    progress.status === "failed" ? "Gagal" : "Sedang berjalan";
  return '<section class="training-progress" role="status">' +
    '<div class="training-progress-heading"><strong>Training ' + stateLabel +
    '</strong><span>' + percentage + '%</span></div>' +
    '<div class="training-progress-track" role="progressbar" aria-label="Progress training" ' +
    'aria-valuemin="0" aria-valuemax="100" aria-valuenow="' + percentage + '">' +
    '<span style="width:' + percentage + '%"></span></div>' +
    '<p>' + esc(progress.stage || "Menyiapkan training...") + '</p></section>';
}

function startTrainingProgressPolling(progressId) {
  let stopped = false;
  let requestPending = false;
  let intervalId;
  const poll = async () => {
    if (stopped || requestPending) return;
    requestPending = true;
    try {
      const progress = await api.trainingProgress(progressId);
      showResult("#datasetResult", trainingProgressMarkup(progress));
    } catch (error) {
      stopped = true;
      clearInterval(intervalId);
      showResult("#datasetResult",
        '<div class="error-panel">Progress training tidak dapat diperbarui: ' +
        esc(error.message) + '. Proses training mungkin tetap berjalan.</div>');
    } finally {
      requestPending = false;
    }
  };
  intervalId = setInterval(poll, 700);
  setTimeout(poll, 300);
  return () => {
    stopped = true;
    clearInterval(intervalId);
  };
}

async function processDataset(upload) {
  const files = upload
    ? Array.from(document.querySelector("#datasetFiles").files)
    : [];
  if (upload && !files.length) {
    showToast("Pilih minimal satu file CSV terlebih dahulu.", "error");
    return;
  }
  if (!upload && !currentDataset?.dataset_id) {
    showToast("Unggah dataset terlebih dahulu.", "error");
    return;
  }

  const buttonElement = document.querySelector(
    upload ? "#uploadDatasetBtn" : "#startTrainingBtn"
  );
  if (!buttonElement) return;
  buttonElement.disabled = true;
  let stopProgressPolling = () => {};
  try {
    if (upload) {
      const newDatasets = [];
      const uploadErrors = [];
      for (let index = 0; index < files.length; index += 1) {
        const file = files[index];
        showResult("#datasetResult", '<div class="loading">Mengunggah dataset ' +
          (index + 1) + ' dari ' + files.length + ': ' + esc(file.name) + '...</div>');
        try {
          const preview = await api.previewDataset(file);
          if (!preview.dataset_id || !Array.isArray(preview.columns) || !preview.columns.length) {
            throw new Error("Metadata kolom tidak tersedia setelah upload.");
          }
          newDatasets.push({
            dataset_id: preview.dataset_id,
            filename: preview.filename || file.name,
            row_count: preview.row_count,
            columns: preview.columns,
            preview_columns: preview.preview_columns,
            preview_columns_truncated: preview.preview_columns_truncated,
            raw_sample: preview.raw_sample,
            text_column: preview.text_column || "",
            label_column: preview.label_column || "",
            label_distribution: preview.label_distribution,
            processed_sample: preview.processed_sample,
            feature_method: "tfidf"
          });
        } catch (error) {
          uploadErrors.push(file.name + ": " + error.message);
        }
      }
      if (newDatasets.length) {
        saveUploadedDatasets([...uploadedDatasets, ...newDatasets]);
        saveCurrentDataset(null);
        await renderPage("dataset");
        showResult("#datasetResult", '<div class="success-panel">' +
          newDatasets.length + ' dataset berhasil diunggah. Pilih dataset dari daftar untuk melihat pratinjau.</div>' +
          (uploadErrors.length
            ? '<div class="error-panel"><b>Upload gagal:</b><br>' +
              uploadErrors.map(esc).join("<br>") + '</div>'
            : ""));
        showToast(newDatasets.length + " dataset berhasil diunggah.", "success");
      } else {
        showResult("#datasetResult", '<div class="error-panel"><b>Dataset tidak berhasil diunggah.</b><br>' +
          uploadErrors.map(esc).join("<br>") + '</div>');
        showToast("Tidak ada dataset yang berhasil diunggah.", "error");
      }
      return;
    }

    const textColumn = currentDataset.text_column;
    const labelColumn = currentDataset.label_column;
    const featureMethod = document.querySelector("#featureMethodSelect").value;
    if (!textColumn || !labelColumn) {
      showToast("Kolom teks dan label tidak dapat ditentukan otomatis.", "error");
      return;
    }
    if (textColumn === labelColumn) {
      showToast("Kolom teks dan kolom label harus berbeda.", "error");
      return;
    }
    saveCurrentDataset({
      ...currentDataset,
      text_column: textColumn,
      label_column: labelColumn,
      feature_method: featureMethod
    });
    showResult("#datasetResult", '<div class="loading">Memeriksa kolom dan menyiapkan sampel preprocessing...</div>');
    const preview = await api.previewDatasetColumns(
      currentDataset.dataset_id,
      currentDataset.filename,
      textColumn,
      labelColumn
    );
    saveCurrentDataset({
      ...currentDataset,
      preview_columns: preview.preview_columns,
      preview_columns_truncated: preview.preview_columns_truncated,
      raw_sample: preview.raw_sample,
      label_distribution: preview.label_distribution,
      processed_sample: preview.processed_sample
    });

    const progressId = createProgressId();
    showResult("#datasetResult", trainingProgressMarkup({
      progress: 0,
      stage: "Mengirim permintaan training...",
      status: "running"
    }));
    const trainingRequest = api.trainDataset(
      currentDataset.dataset_id,
      currentDataset.text_column,
      currentDataset.label_column,
      featureMethod,
      progressId
    );
    stopProgressPolling = startTrainingProgressPolling(progressId);
    const result = await trainingRequest;
    if (result.comparison) {
      const rows = Object.entries(result.comparison).map(([method, item]) => ({
        "Metode": FEATURE_METHOD_LABELS[method] || method,
        "Akurasi": pct(item.metrics.accuracy),
        "Precision": pct(item.metrics.precision),
        "Recall": pct(item.metrics.recall),
        "F1-score": pct(item.metrics.f1_score)
      }));
      const errors = Object.entries(result.comparison_errors || {}).map(([method, message]) =>
        '<li><b>' + esc(FEATURE_METHOD_LABELS[method] || method) + ':</b> ' +
        esc(message) + '</li>'
      ).join("");
      showResult("#datasetResult",
        '<div class="success-panel"><b>' + esc(result.message) + '</b></div>' +
        resultTable(rows) +
        (errors ? '<div class="error-panel"><b>Metode yang gagal:</b><ul>' + errors + '</ul></div>' : "")
      );
      showToast("Perbandingan metode selesai.", "success");
      await renderPage(activePage);
      return;
    }
    showResult("#datasetResult", '<div class="success-panel"><b>' + esc(result.message) +
      '</b><br>' + fmt(result.training_info.total_data) +
      ' data valid diproses. Evaluasi selesai. Hasil tersedia pada halaman Evaluasi Model.</div>');
    showToast("Training dan evaluasi berhasil.", "success");
    await renderPage(activePage);
  } catch (error) {
    stopProgressPolling();
    if (activePage === "dataset") {
      showResult("#datasetResult", '<div class="error-panel">' + esc(error.message) + '</div>');
    }
    showToast(error.message, "error");
  } finally {
    stopProgressPolling();
    if (buttonElement.isConnected) buttonElement.disabled = false;
  }
}

pageView.addEventListener("submit", async event => {
  const formId = event.target.id;
  if (!["detectionForm", "batchForm"].includes(formId)) return;
  event.preventDefault();

  if (formId === "detectionForm") {
    const text = document.querySelector("#detectionText").value.trim();
    const buttonElement = event.target.querySelector("#detectBtn");
    buttonElement.disabled = true;
    showResult("#detectionResult", '<div class="loading">Memeriksa pesan...</div>');
    try {
      const result = await api.predict(text);
      showResult("#detectionResult", renderPrediction(result));
    } catch (error) {
      showResult("#detectionResult", '<div class="error-panel">' + esc(error.message) + '</div>');
      showToast(error.message, "error");
    } finally {
      buttonElement.disabled = false;
    }
    return;
  }

  const texts = document.querySelector("#batchText").value.split(/\r?\n/).map(text => text.trim()).filter(Boolean);
  if (!texts.length) return showToast("Masukkan minimal satu pesan.", "error");
  const buttonElement = document.querySelector("#batchBtn");
  buttonElement.disabled = true;
  showResult("#batchResult", '<div class="loading">Memeriksa ' + texts.length + ' pesan...</div>');
  try {
    const result = await api.predictBatch(texts);
    const rows = result.results.map(item => ({
      Pesan: item.text,
      Prediksi: item.prediction === "spam" ? "Spam" : "Tidak Spam"
    }));
    showResult("#batchResult", '<h3>Hasil ' + result.count + ' pesan</h3>' + resultTable(rows));
  } catch (error) {
    showResult("#batchResult", '<div class="error-panel">' + esc(error.message) + '</div>');
    showToast(error.message, "error");
  } finally {
    buttonElement.disabled = false;
  }
});

pageView.addEventListener("change", event => {
  if (event.target.id === "datasetSelect") {
    const selected = uploadedDatasets.find(
      dataset => dataset.dataset_id === event.target.value
    );
    saveCurrentDataset(selected || null);
    pageView.innerHTML = renderDataset(evaluationInfo);
    return;
  } else if (event.target.id === "evaluationMethod") {
    evaluationMethod = event.target.value;
  } else if (event.target.id === "evaluationExampleCategory") {
    evaluationExampleCategory = event.target.value;
  } else {
    return;
  }
  pageView.innerHTML = renderEvaluation(evaluationInfo);
});

pageView.addEventListener("click", async event => {
  const uploadButton = event.target.closest("#uploadDatasetBtn");
  if (uploadButton) {
    await processDataset(true);
    return;
  }
  const startTrainingButton = event.target.closest("#startTrainingBtn");
  if (startTrainingButton) {
    await processDataset(false);
    return;
  }

  const changeButton = event.target.closest("#changeDatasetBtn");
  if (!changeButton || !currentDataset?.dataset_id) return;
  if (!window.confirm("Dataset aktif, model, dan hasil evaluasi akan direset. Lanjutkan?")) return;
  changeButton.disabled = true;
  try {
    await api.resetDataset(currentDataset.dataset_id);
    saveUploadedDatasets(uploadedDatasets.filter(
      dataset => dataset.dataset_id !== currentDataset.dataset_id
    ));
    saveCurrentDataset(null);
    await renderPage("dataset");
    showToast("Dataset terpilih dan model dihapus. Pilih dataset lain atau upload baru.", "success");
  } catch (error) {
    changeButton.disabled = false;
    showToast(error.message, "error");
  }
});

document.querySelector("#refreshButton").addEventListener("click", async () => {
  const active = await checkServer();
  if (!active) showToast("Backend tidak dapat dihubungi.", "error");
  else {
    showToast("Koneksi backend berhasil.", "success");
    renderPage(location.hash.slice(1) || "dataset");
  }
});
document.querySelector("#mobileMenu").addEventListener("click", () =>
  document.querySelector("#sidebar").classList.toggle("open")
);
document.querySelector("#todayLabel").textContent = new Intl.DateTimeFormat("id-ID", {
  weekday: "short", day: "numeric", month: "short", year: "numeric"
}).format(new Date());
window.addEventListener("hashchange", () =>
  renderPage(location.hash.slice(1) || "dataset")
);
renderPage(location.hash.slice(1) || "dataset");
checkServer();
