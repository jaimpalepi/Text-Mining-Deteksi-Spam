import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
from werkzeug.utils import secure_filename
from text_mining import TextMiningService

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # 64 MiB
CORS(app)  # Untuk development; batasi origin frontend saat deployment.

service = TextMiningService(model_dir=MODEL_DIR)


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "message": "Text Mining API aktif"})


@app.post("/api/preprocess")
def preprocess():
    data = request.get_json(silent=True) or {}
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Field 'text' wajib diisi."}), 400
    return jsonify({"original": text, "processed": service.preprocess(text)})


@app.post("/api/dataset/preview")
def dataset_preview():
    """Membaca metadata dan contoh baris CSV tanpa melatih model."""
    if "file" not in request.files:
        return jsonify({"error": "Pilih file CSV terlebih dahulu."}), 400
    file = request.files["file"]
    if not file.filename or not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "File harus berformat CSV."}), 400
    try:
        df = pd.read_csv(file, nrows=100000)
        columns = [str(c) for c in df.columns]
        text_column = request.form.get("text_column", "")
        label_column = request.form.get("label_column", "")
        distribution = {}
        if label_column in df.columns:
            distribution = {str(k): int(v) for k, v in df[label_column].fillna("(kosong)").value_counts().items()}
        sample = df.head(8).fillna("").astype(str).to_dict(orient="records")
        return jsonify({
            "filename": secure_filename(file.filename),
            "row_count": int(len(df)),
            "columns": columns,
            "sample": sample,
            "text_column": text_column,
            "label_column": label_column,
            "label_distribution": distribution
        })
    except Exception as exc:
        return jsonify({"error": f"CSV tidak dapat dibaca: {exc}"}), 400


@app.post("/api/train")
def train():
    """Upload CSV dengan kolom teks dan label; nama kolom dapat dikonfigurasi."""
    if "file" not in request.files:
        return jsonify({"error": "Upload file CSV dengan field bernama 'file'."}), 400

    file = request.files["file"]
    if not file.filename or not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "File harus berformat CSV."}), 400

    text_column = request.form.get("text_column", "text")
    label_column = request.form.get("label_column", "label")
    filename = secure_filename(file.filename)
    path = os.path.join(UPLOAD_DIR, filename)
    file.save(path)

    try:
        df = pd.read_csv(path)
        result = service.train(
            df,
            text_column=text_column,
            label_column=label_column,
            test_size=float(request.form.get("test_size", 0.2)),
            random_state=int(request.form.get("random_state", 42)),
        )
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Training gagal")
        return jsonify({"error": f"Training gagal: {exc}"}), 500


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Field 'text' wajib diisi."}), 400
    try:
        return jsonify(service.predict(text))
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409


@app.post("/api/predict/batch")
def predict_batch():
    data = request.get_json(silent=True) or {}
    texts = data.get("texts")
    if not isinstance(texts, list) or not texts:
        return jsonify({"error": "Field 'texts' harus berupa array teks dan tidak kosong."}), 400
    if not all(isinstance(item, str) for item in texts):
        return jsonify({"error": "Semua elemen 'texts' harus berupa string."}), 400
    try:
        return jsonify({"count": len(texts), "results": service.predict_batch(texts)})
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409


@app.post("/api/summarize")
def summarize():
    data = request.get_json(silent=True) or {}
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Field 'text' wajib diisi."}), 400
    try:
        ratio = float(data.get("ratio", 0.3))
        max_sentences = int(data.get("max_sentences", 5))
        return jsonify(service.summarize(text, ratio=ratio, max_sentences=max_sentences))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/model/info")
def model_info():
    return jsonify(service.model_info())


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
