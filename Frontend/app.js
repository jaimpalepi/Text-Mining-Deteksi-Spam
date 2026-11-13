const API_BASE = "http://localhost:5000/api";

const $ = (id) => document.getElementById(id);
let selectedFile = null;
let toastTimer;

function showToast(message) {
  const toast = $("toast");
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("show"), 3200);
}

async function apiRequest(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, options);
  } catch (error) {
    throw new Error("Tidak dapat terhubung ke backend. Pastikan Flask berjalan di http://localhost:5000.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Request gagal (${response.status}).`);
  return data;
}

function setLoading(button, loading, label) {
  if (loading) {
    button.dataset.originalText = button.innerHTML;
    button.disabled = true;
    button.textContent = label || "Memproses...";
  } else {
    button.disabled = false;
    if (button.dataset.originalText) button.innerHTML = button.dataset.originalText;
  }
}

function navigate(view) {
  document.querySelectorAll(".page-view").forEach(el => el.classList.toggle("active", el.id === `view-${view}`));
  document.querySelectorAll(".nav-link").forEach(el => el.classList.toggle("active", el.dataset.view === view));
  const labels = {overview:"Ringkasan",detect:"Deteksi Spam",summarize:"Ringkasan Teks",training:"Training Model"};
  $("breadcrumbCurrent").textContent = labels[view] || "Ringkasan";
  window.scrollTo({top:0,behavior:"smooth"});
}
document.querySelectorAll("[data-view]").forEach(btn => btn.addEventListener("click", () => navigate(btn.dataset.view)));
document.querySelectorAll("[data-go]").forEach(btn => btn.addEventListener("click", () => navigate(btn.dataset.go)));

async function refreshModelInfo() {
  try {
    const data = await apiRequest("/model/info");
    const trained = data.trained;
    $("overviewModel").textContent = trained ? "Terlatih" : "Belum ada";
    $("overviewModelNote").textContent = trained ? "Model siap digunakan" : "Latih model untuk memulai";
    $("modelEmpty").classList.toggle("hidden", trained);
    const m = data.metrics || {};
    const fmt = value => Number.isFinite(Number(value)) ? `${(Number(value)*100).toFixed(1)}%` : "—";
    $("overviewAccuracy").textContent = fmt(m.accuracy);
    $("overviewPrecision").textContent = fmt(m.precision);
    $("overviewF1").textContent = fmt(m.f1_score);
    $("trainAccuracy").textContent = fmt(m.accuracy);
    $("trainPrecision").textContent = fmt(m.precision);
    $("trainRecall").textContent = fmt(m.recall);
    $("trainF1").textContent = fmt(m.f1_score);
    const info = data.training_info || {};
    $("infoAlgorithm").textContent = info.algorithm || "LinearSVC";
    $("infoVectorizer").textContent = info.vectorizer || "TF-IDF";
    $("infoTotal").textContent = info.total_data ?? "—";
    $("infoTrain").textContent = info.train_data ?? "—";
    $("infoTest").textContent = info.test_data ?? "—";
    if (m.confusion_matrix?.matrix) {
      const matrix = m.confusion_matrix.matrix;
      $("confusionMatrix").innerHTML = `<table><thead><tr><th>Aktual \\ Prediksi</th><th>Ham</th><th>Spam</th></tr></thead><tbody><tr><th>Ham</th><td>${matrix[0]?.[0] ?? 0}</td><td>${matrix[0]?.[1] ?? 0}</td></tr><tr><th>Spam</th><td>${matrix[1]?.[0] ?? 0}</td><td>${matrix[1]?.[1] ?? 0}</td></tr></tbody></table>`;
      $("confusionWrap").classList.remove("hidden");
    } else {
      $("confusionWrap").classList.add("hidden");
    }
  } catch (error) {
    console.warn(error.message);
  }
}

async function checkServer() {
  try {
    await apiRequest("/health");
    $("serverDot").className = "status-dot online";
    $("serverStatus").textContent = "Server terhubung";
  } catch {
    $("serverDot").className = "status-dot offline";
    $("serverStatus").textContent = "Server tidak aktif";
  }
}

$("refreshInfo").addEventListener("click", async () => {
  await refreshModelInfo();
  await checkServer();
  showToast("Informasi dashboard diperbarui.");
});
$("refreshTrainingInfo").addEventListener("click", refreshModelInfo);

// Single-message prediction
$("singleText").addEventListener("input", e => $("singleCharCount").textContent = `${e.target.value.length} karakter`);
$("clearSingle").addEventListener("click", () => {
  $("singleText").value = "";
  $("singleCharCount").textContent = "0 karakter";
  $("singleResult").classList.add("hidden");
  $("singlePlaceholder").classList.remove("hidden");
});
$("predictButton").addEventListener("click", async () => {
  const text = $("singleText").value.trim();
  if (!text) return showToast("Masukkan pesan yang ingin dianalisis.");
  const button = $("predictButton");
  setLoading(button,true,"Menganalisis...");
  try {
    const result = await apiRequest("/predict", {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({text})
    });
    const spam = result.prediction === "spam";
    $("singleResultLabel").textContent = spam ? "SPAM" : "HAM";
    $("singleResultLabel").className = `result-label ${spam ? "" : "ham"}`;
    $("singleResultTitle").textContent = spam ? "Pesan terdeteksi sebagai spam" : "Pesan terdeteksi bukan spam";
    $("singleResultDescription").textContent = spam
      ? "Model mengklasifikasikan pesan ini sebagai spam. Periksa isi dan sumber pesan sebelum mengambil tindakan."
      : "Model mengklasifikasikan pesan ini sebagai ham (bukan spam).";
    $("singleScore").textContent = result.decision_score;
    $("singleProcessed").textContent = result.processed_text || "(tidak ada token tersisa setelah preprocessing)";
    $("singlePlaceholder").classList.add("hidden");
    $("singleResult").classList.remove("hidden");
  } catch(error) { showToast(error.message); }
  finally { setLoading(button,false); }
});

// Batch prediction: one message per line
$("batchButton").addEventListener("click", async () => {
  const texts = $("batchText").value.split(/\r?\n/).map(s=>s.trim()).filter(Boolean);
  if (!texts.length) return showToast("Masukkan minimal satu pesan untuk analisis massal.");
  const button = $("batchButton");
  setLoading(button,true,"Menganalisis...");
  try {
    const data = await apiRequest("/predict/batch", {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({texts})
    });
    const rows = data.results.map((r,i)=>`<tr><td>${i+1}</td><td>${escapeHtml(r.text)}</td><td><span class="status-tag ${r.prediction==="ham"?"ham":""}">${r.prediction.toUpperCase()}</span></td><td>${r.decision_score}</td></tr>`).join("");
    $("batchResults").innerHTML = `<table><thead><tr><th>#</th><th>Pesan</th><th>Prediksi</th><th>Score</th></tr></thead><tbody>${rows}</tbody></table>`;
    $("batchResults").classList.remove("hidden");
    showToast(`${data.count} pesan berhasil dianalisis.`);
  } catch(error) { showToast(error.message); }
  finally { setLoading(button,false); }
});

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]));
}

// Summarization
$("summaryInput").addEventListener("input",e=>$("summaryCharCount").textContent=`${e.target.value.length} karakter`);
$("clearSummary").addEventListener("click",()=>{
  $("summaryInput").value="";
  $("summaryCharCount").textContent="0 karakter";
  $("summaryResult").classList.add("hidden");
  $("summaryPlaceholder").classList.remove("hidden");
  $("copySummary").classList.add("hidden");
});
$("summarizeButton").addEventListener("click",async()=>{
  const text=$("summaryInput").value.trim();
  if(!text)return showToast("Masukkan teks yang ingin diringkas.");
  const button=$("summarizeButton");
  setLoading(button,true,"Membuat ringkasan...");
  try{
    const result=await apiRequest("/summarize",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({text,ratio:Number($("summaryRatio").value),max_sentences:Number($("maxSentences").value)})
    });
    $("summaryText").textContent=result.summary;
    $("originalSentences").textContent=result.total_sentences ?? 0;
    $("selectedSentences").textContent=result.summary_sentences ?? result.sentences?.length ?? 0;
    $("summaryPlaceholder").classList.add("hidden");
    $("summaryResult").classList.remove("hidden");
    $("copySummary").classList.remove("hidden");
  }catch(error){showToast(error.message);}
  finally{setLoading(button,false);}
});
$("copySummary").addEventListener("click",async()=>{
  try{await navigator.clipboard.writeText($("summaryText").textContent);showToast("Ringkasan disalin.");}
  catch{showToast("Tidak dapat mengakses clipboard pada browser ini.");}
});

// Dataset upload and training
$("datasetFile").addEventListener("change",e=>{
  const file=e.target.files[0];
  if(!file)return;
  if(!file.name.toLowerCase().endsWith(".csv")){showToast("Pilih file dengan format CSV.");e.target.value="";return;}
  selectedFile=file;
  $("fileName").textContent=file.name;
  $("fileSelected").classList.remove("hidden");
  $("uploadZone").classList.add("hidden");
});
$("removeFile").addEventListener("click",()=>{
  selectedFile=null;$("datasetFile").value="";
  $("fileSelected").classList.add("hidden");$("uploadZone").classList.remove("hidden");
});
$("trainButton").addEventListener("click",async()=>{
  if(!selectedFile)return showToast("Pilih dataset CSV terlebih dahulu.");
  const form=new FormData();
  form.append("file",selectedFile);
  form.append("text_column",$("textColumn").value.trim()||"text");
  form.append("label_column",$("labelColumn").value.trim()||"label");
  form.append("test_size",$("testSize").value);
  form.append("random_state",$("randomState").value||"42");
  const button=$("trainButton");
  const msg=$("trainingMessage");
  setLoading(button,true,"Melatih model...");
  msg.classList.add("hidden");
  try{
    const result=await apiRequest("/train",{method:"POST",body:form});
    msg.textContent=`${result.message} Total data: ${result.training_info.total_data}. Training: ${result.training_info.train_data}. Testing: ${result.training_info.test_data}.`;
    msg.className="inline-message success";
    showToast("Training model berhasil.");
    await refreshModelInfo();
  }catch(error){
    msg.textContent=error.message;
    msg.className="inline-message error";
    showToast(error.message);
  }finally{setLoading(button,false);}
});

// Initial state
checkServer();
refreshModelInfo();
