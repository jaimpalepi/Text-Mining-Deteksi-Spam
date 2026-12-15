import os
import re
import uuid
from threading import Lock
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
from werkzeug.utils import secure_filename
from text_mining import TextMiningService

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LEGACY_UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
APP_DATA_DIR = os.environ.get("LOCALAPPDATA") or os.path.join(
    os.path.expanduser("~"), ".textguard"
)
UPLOAD_DIR = os.path.join(APP_DATA_DIR, "TextGuard", "uploads")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # 64 MiB
CORS(app)  # Untuk development; batasi origin frontend saat deployment.

service = TextMiningService(model_dir=MODEL_DIR)
training_progress = {}
training_progress_lock = Lock()


def _set_training_progress(progress_id, dataset_id, percentage, stage,
                           status="running", error=None):
    with training_progress_lock:
        training_progress[progress_id] = {
            "progress_id": progress_id,
            "dataset_id": dataset_id,
            "progress": max(0, min(100, int(percentage))),
            "stage": stage,
            "status": status,
            "error": error
        }
        if len(training_progress) > 100:
            for old_id, item in list(training_progress.items()):
                if item["status"] != "running":
                    training_progress.pop(old_id, None)
                    if len(training_progress) <= 80:
                        break


def _dataset_path(dataset_id):
    if not re.fullmatch(r"[a-f0-9]{32}", dataset_id or ""):
        return None
    filename = f"{dataset_id}.csv"
    path = os.path.join(UPLOAD_DIR, filename)
    if os.path.isfile(path):
        return path
    legacy_path = os.path.join(LEGACY_UPLOAD_DIR, filename)
    return legacy_path if os.path.isfile(legacy_path) else path


def _infer_dataset_columns(df):
    columns = [str(column) for column in df.columns]
    normalized_names = {
        column: re.sub(r"[^a-z0-9]+", "", column.lower())
        for column in columns
    }
    label_values = {"spam", "ham", "0", "1", "yes", "no", "true", "false"}
    label_scores = {}
    for column in columns:
        name = normalized_names[column]
        values = {
            str(value).strip().lower()
            for value in df[column].dropna().head(1000)
        }
        score = 0
        if name in {"label", "class", "target", "category", "type"}:
            score += 100
        if "label" in name:
            score += 80
        if "spam" in name or "ham" in name:
            score += 100
        if values and len(values) <= 10 and values <= label_values:
            score += 60
        if values & {"spam", "ham"}:
            score += 100
        label_scores[column] = score

    label_column = max(columns, key=lambda column: label_scores[column])
    if label_scores[label_column] < 100:
        raise ValueError(
            "Kolom label spam/ham tidak dapat ditentukan secara otomatis."
        )

    text_scores = {}
    for column in columns:
        if column == label_column:
            continue
        name = normalized_names[column]
        average_length = df[column].dropna().astype(str).str.len().mean()
        average_length = float(average_length) if pd.notna(average_length) else 0
        score = min(average_length, 200) / 10
        if name in {
            "text", "message", "content", "body", "emailtext",
            "pesan", "isipesan", "isi", "email"
        }:
            score += 120
        if name in {
            "email", "emailcontent", "message_text", "messagetext",
            "pesanemail", "teks"
        }:
            score += 110
        if "text" in name:
            score += 100
        if (
            "message" in name or "content" in name or "body" in name
            or "pesan" in name or "isi" in name
        ):
            score += 80
        if "subject" in name:
            score += 50
        text_scores[column] = score

    text_column = max(text_scores, key=lambda column: text_scores[column])
    if text_scores[text_column] < 70:
        raise ValueError(
            "Kolom teks tidak dapat ditentukan secara otomatis."
        )
    return text_column, label_column


def _dataset_preview(path, filename, dataset_id, text_column=None, label_column=None):
    df = pd.read_csv(path, nrows=100000)
    columns = [str(column) for column in df.columns]
    processed_sample = []
    distribution = {}
    auto_inferred = not text_column and not label_column
    if not text_column and not label_column:
        text_column, label_column = _infer_dataset_columns(df)
    if text_column or label_column:
        if not text_column or not label_column:
            raise ValueError("Pilih kolom teks dan kolom label.")
        if text_column not in df.columns:
            raise ValueError(
                f"Kolom teks '{text_column}' tidak ditemukan. Kolom tersedia: {', '.join(columns)}"
            )
        if label_column not in df.columns:
            raise ValueError(
                f"Kolom label '{label_column}' tidak ditemukan. Kolom tersedia: {', '.join(columns)}"
            )

        distribution = {
            str(key): int(value)
            for key, value in df[label_column].fillna("(kosong)").value_counts().items()
        }
        sample_df = df.head(8).fillna("")
        use_stemming = service._should_use_stemming(df[text_column].dropna().astype(str))
        for _, row in sample_df.iterrows():
            original = str(row[text_column])
            sample_text = original[:500]
            processed_sample.append({
                "original_text": sample_text,
                "text_truncated": len(original) > 500,
                "processed_text": service.preprocess(sample_text, use_stemming=use_stemming),
                "label": str(row[label_column])
            })

    preview_columns = list(df.columns[:12])
    if not auto_inferred:
        for selected_column in (text_column, label_column):
            if selected_column and selected_column in df.columns and selected_column not in preview_columns:
                preview_columns.append(selected_column)

    def preview_value(value):
        text = str(value)
        return text if len(text) <= 240 else text[:240] + "..."

    raw_sample = [
        {
            str(column): preview_value(row[column])
            for column in preview_columns
        }
        for _, row in df.head(5).fillna("").iterrows()
    ]

    return {
        "dataset_id": dataset_id,
        "filename": filename,
        "row_count": int(len(df)),
        "columns": columns,
        "preview_columns": [str(column) for column in preview_columns],
        "preview_columns_truncated": len(preview_columns) < len(columns),
        "raw_sample": raw_sample,
        "processed_sample": processed_sample,
        "text_column": text_column,
        "label_column": label_column,
        "label_distribution": distribution
    }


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
    """Upload CSV for inspection, or validate selected columns for preprocessing."""
    uploaded_here = False
    dataset_id = request.form.get("dataset_id")
    if dataset_id:
        path = _dataset_path(dataset_id)
        if not path or not os.path.isfile(path):
            return jsonify({"error": "Dataset tidak ditemukan. Unggah kembali dari halaman Dataset."}), 404
        filename = secure_filename(request.form.get("filename", "")) or "dataset.csv"
    else:
        if "file" not in request.files:
            return jsonify({"error": "Pilih file CSV terlebih dahulu."}), 400
        file = request.files["file"]
        if not file.filename or not file.filename.lower().endswith(".csv"):
            return jsonify({"error": "File harus berformat CSV."}), 400
        dataset_id = uuid.uuid4().hex
        path = os.path.join(UPLOAD_DIR, f"{dataset_id}.csv")
        filename = secure_filename(file.filename)
        uploaded_here = True

    text_column = request.form.get("text_column") or None
    label_column = request.form.get("label_column") or None
    try:
        if uploaded_here:
            file.save(path)
        return jsonify(_dataset_preview(path, filename, dataset_id, text_column, label_column))
    except Exception as exc:
        if uploaded_here and os.path.exists(path):
            os.remove(path)
        return jsonify({"error": f"CSV tidak dapat dibaca: {exc}"}), 400


@app.post("/api/dataset/reset")
def dataset_reset():
    data = request.get_json(silent=True) or {}
    dataset_id = data.get("dataset_id")
    path = _dataset_path(dataset_id)
    if not path:
        return jsonify({"error": "ID dataset tidak valid."}), 400
    try:
        service.reset()
        if os.path.exists(path):
            os.remove(path)
        return jsonify({"message": "Dataset aktif dan model berhasil direset."})
    except OSError as exc:
        app.logger.exception("Reset dataset gagal")
        return jsonify({"error": f"Reset dataset gagal: {exc}"}), 500


@app.post("/api/train")
def train():
    """Latih model dari dataset yang sudah diunggah atau dari CSV langsung."""
    dataset_id = request.form.get("dataset_id")
    if dataset_id:
        path = _dataset_path(dataset_id)
        if not path or not os.path.isfile(path):
            return jsonify({"error": "Dataset tidak ditemukan. Unggah kembali dari halaman Dataset."}), 404
    else:
        if "file" not in request.files:
            return jsonify({"error": "Upload CSV atau pilih dataset yang sudah diunggah."}), 400
        file = request.files["file"]
        if not file.filename or not file.filename.lower().endswith(".csv"):
            return jsonify({"error": "File harus berformat CSV."}), 400
        dataset_id = uuid.uuid4().hex
        path = os.path.join(UPLOAD_DIR, f"{dataset_id}.csv")
        file.save(path)

    text_column = request.form.get("text_column", "text")
    label_column = request.form.get("label_column", "label")
    feature_method = request.form.get("feature_method", "tfidf")
    progress_id = request.form.get("progress_id") or uuid.uuid4().hex
    if not re.fullmatch(r"[a-f0-9]{32}", progress_id):
        return jsonify({"error": "ID progress training tidak valid."}), 400

    _set_training_progress(
        progress_id, dataset_id, 0, "Membaca dataset dan menyiapkan training..."
    )
    try:
        df = pd.read_csv(path)
        _set_training_progress(
            progress_id, dataset_id, 5, "Dataset selesai dibaca."
        )
        result = service.train(
            df,
            text_column=text_column,
            label_column=label_column,
            test_size=float(request.form.get("test_size", 0.2)),
            random_state=int(request.form.get("random_state", 42)),
            dataset_id=dataset_id,
            feature_method=feature_method,
            progress_callback=lambda percentage, stage: _set_training_progress(
                progress_id, dataset_id, percentage, stage
            )
        )
        _set_training_progress(
            progress_id, dataset_id, 100, "Training selesai.", status="completed"
        )
        return jsonify(result)
    except ValueError as exc:
        _set_training_progress(
            progress_id, dataset_id, 100, "Training gagal.",
            status="failed", error=str(exc)
        )
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Training gagal")
        _set_training_progress(
            progress_id, dataset_id, 100, "Training gagal.",
            status="failed", error=str(exc)
        )
        return jsonify({"error": f"Training gagal: {exc}"}), 500


@app.get("/api/train/progress/<progress_id>")
def train_progress(progress_id):
    if not re.fullmatch(r"[a-f0-9]{32}", progress_id or ""):
        return jsonify({"error": "ID progress training tidak valid."}), 400
    with training_progress_lock:
        progress = training_progress.get(progress_id)
    if progress is None:
        return jsonify({"error": "Progress training tidak ditemukan."}), 404
    return jsonify(progress)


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
