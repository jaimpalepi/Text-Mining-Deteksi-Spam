import { API_BASE_URL, REQUEST_TIMEOUT_MS } from "../config.js";

async function request(path, options = {}, timeoutMs = REQUEST_TIMEOUT_MS) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...options, signal: controller.signal,
      headers: { Accept: "application/json", ...(options.headers || {}) }
    });
    const type = response.headers.get("content-type") || "";
    const payload = type.includes("application/json") ? await response.json() : await response.text();
    if (!response.ok) throw new Error(payload?.error || payload?.message || `HTTP ${response.status}`);
    return payload;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("Permintaan terlalu lama. Coba lagi.");
    throw error;
  } finally { clearTimeout(timeout); }
}
const json = data => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
export const api = {
  health: () => request("/api/health"),
  modelInfo: () => request("/api/model/info"),
  previewDataset: file => {
    const f = new FormData();
    f.append("file", file);
    return request("/api/dataset/preview", { method: "POST", body: f }, 60000);
  },
  previewDatasetColumns: (datasetId, filename, textColumn, labelColumn) => {
    const f = new FormData();
    f.append("dataset_id", datasetId);
    f.append("filename", filename);
    f.append("text_column", textColumn);
    f.append("label_column", labelColumn);
    return request("/api/dataset/preview", { method: "POST", body: f }, 60000);
  },
  resetDataset: datasetId => request("/api/dataset/reset", json({ dataset_id: datasetId })),
  trainingProgress: progressId => request(`/api/train/progress/${progressId}`),
  trainDataset: (datasetId, textColumn, labelColumn, featureMethod = "tfidf",
                 progressId) => {
    const f = new FormData();
    f.append("dataset_id", datasetId);
    f.append("text_column", textColumn);
    f.append("label_column", labelColumn);
    f.append("feature_method", featureMethod);
    if (progressId) f.append("progress_id", progressId);
    f.append("test_size", "0.2");
    f.append("random_state", "42");
    return request("/api/train", { method: "POST", body: f }, 600000);
  },
  train: (file, textColumn, labelColumn, testSize, randomState) => {
    const f = new FormData(); f.append("file", file); f.append("text_column", textColumn); f.append("label_column", labelColumn); f.append("test_size", testSize); f.append("random_state", randomState);
    return request("/api/train", { method: "POST", body: f }, 600000);
  },
  preprocess: text => request("/api/preprocess", json({ text })),
  predict: text => request("/api/predict", json({ text })),
  predictBatch: texts => request("/api/predict/batch", json({ texts })),
  summarize: (text, ratio, max_sentences) => request("/api/summarize", json({ text, ratio, max_sentences }), 60000)
};
