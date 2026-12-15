import os
import re
import string
import json
import joblib
import numpy as np
import pandas as pd
from collections import Counter
from functools import lru_cache
from gensim.models import FastText, Word2Vec
from gensim.models.callbacks import CallbackAny2Vec
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

TOKENIZER = RegexpTokenizer(r"[a-zA-ZÀ-ÿ0-9]+")
FEATURE_METHODS = ("tfidf", "word2vec", "fasttext")
FEATURE_METHOD_NAMES = {
    "tfidf": "TF-IDF (unigram + bigram)",
    "word2vec": "Word2Vec (rata-rata vektor)",
    "fasttext": "FastText (rata-rata vektor subword)"
}


class EmbeddingEpochProgress(CallbackAny2Vec):
    def __init__(self, progress_callback, method_name, total_epochs=20):
        self.progress_callback = progress_callback
        self.method_name = method_name
        self.total_epochs = total_epochs
        self.epoch = 0

    def on_epoch_end(self, model):
        self.epoch += 1
        progress = 45 + round(self.epoch / self.total_epochs * 27)
        self.progress_callback(
            progress,
            f"Melatih {self.method_name}: epoch {self.epoch}/{self.total_epochs}"
        )


class TextMiningService:
    def __init__(self, model_dir="models"):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.model_path = os.path.join(model_dir, "spam_model.joblib")
        self.comparison_path = os.path.join(model_dir, "comparison_results.json")
        self.stemmer = StemmerFactory().create_stemmer()
        try:
            self.stop_words = set(stopwords.words("indonesian"))
        except LookupError:
            self.stop_words = set()
        # Tambahan kata umum Indonesia; dapat disesuaikan dengan karakteristik dataset.
        self.stop_words.update({
            "yg", "dgn", "dlm", "utk", "tdk", "gak", "nggak", "aja",
            "nih", "sih", "nya", "kok", "deh", "dong"
        })
        self.vectorizer = None
        self.embedding_model = None
        self.classifier = None
        self.metrics = None
        self.training_info = None
        self.evaluation_samples = None
        self.use_stemming = True
        self.feature_method = "tfidf"
        self.embedding_model_name = None
        self.comparison_results = {}
        self._load_comparison()
        self._load_model()

    def preprocess(self, text, use_stemming=None):
        text = str(text).lower()
        text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
        text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", " EMAIL ", text)
        text = re.sub(r"\b\d{5,}\b", " NUMBER ", text)
        tokens = TOKENIZER.tokenize(text)
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 1]
        # Sastrawi digunakan untuk stemming bahasa Indonesia.
        should_stem = self.use_stemming if use_stemming is None else use_stemming
        if should_stem:
            tokens = [self._stem_token(t) for t in tokens]
        return " ".join(tokens)

    @lru_cache(maxsize=50000)
    def _stem_token(self, token):
        return self.stemmer.stem(token)

    def _should_use_stemming(self, texts):
        english_hits = 0
        indonesian_hits = 0
        for text in texts.head(1000):
            for token in TOKENIZER.tokenize(str(text).lower()):
                if token in ENGLISH_STOP_WORDS:
                    english_hits += 1
                if token in self.stop_words:
                    indonesian_hits += 1
        clearly_english = english_hits >= 100 and english_hits > indonesian_hits * 3
        return not clearly_english

    @staticmethod
    def _normalize_label(value):
        label = str(value).strip().lower()
        mapping = {
            "spam": "spam", "1": "spam", "yes": "spam",
            "ham": "ham", "not spam": "ham", "non-spam": "ham",
            "nonspam": "ham", "0": "ham", "no": "ham"
        }
        return mapping.get(label, label)

    def train(self, df, text_column="text", label_column="label",
              test_size=0.2, random_state=42, dataset_id=None,
              feature_method="tfidf", progress_callback=None):
        self._prepare_comparison_dataset(dataset_id)
        if feature_method == "all":
            return self.train_comparison(
                df, text_column=text_column, label_column=label_column,
                test_size=test_size, random_state=random_state,
                dataset_id=dataset_id, progress_callback=progress_callback
            )
        if feature_method not in FEATURE_METHODS:
            raise ValueError(
                "Metode fitur tidak dikenal. Gunakan tfidf, word2vec, atau fasttext."
            )
        result = self._train_single(
            df, text_column=text_column, label_column=label_column,
            test_size=test_size, random_state=random_state,
            dataset_id=dataset_id, feature_method=feature_method,
            progress_callback=progress_callback
        )
        self._record_comparison(feature_method, result)
        return result

    def _train_single(self, df, text_column="text", label_column="label",
                      test_size=0.2, random_state=42, dataset_id=None,
                      feature_method="tfidf", progress_callback=None):
        self._report_progress(progress_callback, 2, "Memeriksa kolom dataset...")
        if text_column not in df.columns or label_column not in df.columns:
            raise ValueError(
                f"Kolom tidak ditemukan. Kolom CSV tersedia: {', '.join(map(str, df.columns))}"
            )
        if not 0.1 <= test_size <= 0.4:
            raise ValueError("test_size harus berada di antara 0.1 sampai 0.4.")

        data = df[[text_column, label_column]].dropna().copy()
        data[text_column] = data[text_column].astype(str).str.strip()
        data[label_column] = data[label_column].map(self._normalize_label)
        data = data[data[text_column] != ""]
        data = data[data[label_column].isin(["spam", "ham"])]
        self._report_progress(progress_callback, 10, "Memvalidasi data dan label...")

        if len(data) < 10:
            raise ValueError("Dataset terlalu kecil. Sediakan minimal 10 baris berlabel spam/ham.")
        if data[label_column].nunique() != 2:
            raise ValueError("Dataset harus memiliki dua kelas: spam dan ham.")
        if data[label_column].value_counts().min() < 2:
            raise ValueError("Setiap kelas minimal harus memiliki 2 data.")

        self._report_progress(progress_callback, 12, "Mendeteksi bahasa dan menyiapkan preprocessing...")
        self.use_stemming = self._should_use_stemming(data[text_column])
        processed_texts = []
        progress_step = max(1, len(data) // 20)
        for index, text in enumerate(data[text_column], start=1):
            processed_texts.append(self.preprocess(text))
            if index % progress_step == 0 or index == len(data):
                percentage = 15 + round(index / len(data) * 20)
                self._report_progress(
                    progress_callback, percentage,
                    f"Preprocessing teks ({index:,}/{len(data):,})..."
                )
        X = pd.Series(processed_texts, index=data.index)
        y = data[label_column]
        if X.str.strip().eq("").any():
            keep = X.str.strip().ne("")
            X, y = X[keep], y[keep]
        if y.value_counts().min() < 2:
            raise ValueError("Data setelah preprocessing tidak cukup untuk kedua kelas.")

        processed_data_count = len(X)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        self._report_progress(progress_callback, 40, "Membagi data training dan pengujian...")
        self.feature_method = feature_method
        X_train_vec, X_test_vec = self._fit_feature_extractor(
            feature_method, X_train, X_test, random_state,
            progress_callback=progress_callback
        )

        self._report_progress(progress_callback, 87, "Melatih classifier LinearSVC...")
        self.classifier = LinearSVC(class_weight="balanced", random_state=random_state)
        self.classifier.fit(X_train_vec, y_train)
        predictions = self.classifier.predict(X_test_vec)
        self._report_progress(progress_callback, 94, "Menghitung hasil evaluasi...")
        self.evaluation_samples = self._build_evaluation_samples(
            data[text_column], X_test, y_test, predictions, X_test_vec,
            random_state=random_state
        )

        labels = ["ham", "spam"]
        cm = confusion_matrix(y_test, predictions, labels=labels)
        self.metrics = {
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "precision": round(float(precision_score(y_test, predictions, pos_label="spam", zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, predictions, pos_label="spam", zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, predictions, pos_label="spam", zero_division=0)), 4),
            "confusion_matrix": {
                "labels": labels,
                "matrix": cm.tolist()
            },
            "classification_report": classification_report(
                y_test, predictions, labels=labels, output_dict=True, zero_division=0
            )
        }
        self.training_info = {
            "total_data": int(processed_data_count),
            "train_data": int(len(X_train)),
            "test_data": int(len(X_test)),
            "train_percentage": round(len(X_train) / processed_data_count, 4),
            "test_percentage": round(len(X_test) / processed_data_count, 4),
            "removed_data": int(len(data) - processed_data_count),
            "dataset_id": dataset_id,
            "class_distribution": {
                str(k): int(v) for k, v in y.value_counts().items()
            },
            "text_column": text_column,
            "label_column": label_column,
            "algorithm": "LinearSVC",
            "feature_method": feature_method,
            "vectorizer": FEATURE_METHOD_NAMES[feature_method],
            "stemming": "Sastrawi" if self.use_stemming else "skipped for English-dominant data"
        }
        artifact = {
            "vectorizer": self.vectorizer,
            "embedding_model": self.embedding_model,
            "classifier": self.classifier,
            "metrics": self.metrics,
            "training_info": self.training_info,
            "evaluation_samples": self.evaluation_samples,
            "use_stemming": self.use_stemming,
            "feature_method": feature_method,
            "embedding_model_name": self.embedding_model_name
        }
        self._report_progress(progress_callback, 98, "Menyimpan model dan hasil evaluasi...")
        temporary_path = self.model_path + ".tmp"
        joblib.dump(artifact, temporary_path, compress=3)
        os.replace(temporary_path, self.model_path)
        self._report_progress(progress_callback, 100, "Training selesai.")
        return {"message": "Training berhasil.", "metrics": self.metrics,
                "training_info": self.training_info,
                "evaluation_samples": self.evaluation_samples}

    def _fit_feature_extractor(self, feature_method, X_train, X_test,
                               random_state, progress_callback=None):
        self.embedding_model = None
        self.embedding_model_name = None
        self.vectorizer = None

        if feature_method == "tfidf":
            self._report_progress(progress_callback, 45, "Membentuk fitur TF-IDF...")
            self.vectorizer = TfidfVectorizer(
                ngram_range=(1, 2), max_features=10000, sublinear_tf=True
            )
            X_train_vec = self.vectorizer.fit_transform(X_train)
            X_test_vec = self.vectorizer.transform(X_test)
            self._report_progress(progress_callback, 85, "Fitur TF-IDF selesai dibentuk.")
            return X_train_vec, X_test_vec

        sentences = [text.split() for text in X_train]
        epoch_progress = None
        if feature_method == "word2vec":
            self._report_progress(progress_callback, 43, "Menyiapkan model Word2Vec...")
            if progress_callback:
                epoch_progress = EmbeddingEpochProgress(progress_callback, "Word2Vec")
            self.embedding_model = Word2Vec(
                sentences=sentences, vector_size=100, window=5,
                min_count=1,
                workers=max(1, min(4, os.cpu_count() or 1)),
                sg=0, seed=random_state,
                epochs=20,
                callbacks=[epoch_progress] if epoch_progress else []
            )
            self.embedding_model_name = "word2vec-dataset"
        elif feature_method == "fasttext":
            self._report_progress(progress_callback, 43, "Menyiapkan model FastText...")
            if progress_callback:
                epoch_progress = EmbeddingEpochProgress(progress_callback, "FastText")
            self.embedding_model = FastText(
                sentences=sentences, vector_size=100, window=5,
                min_count=1,
                workers=max(1, min(4, os.cpu_count() or 1)),
                sg=1, seed=random_state,
                epochs=20,
                callbacks=[epoch_progress] if epoch_progress else []
            )
            self.embedding_model_name = "fasttext-dataset"
        else:
            raise ValueError("Metode fitur tidak dikenal.")

        self.embedding_model.callbacks = []
        self._report_progress(progress_callback, 74, "Menyusun vektor pesan dari embedding...")
        X_train_vec = self._document_vectors(
            X_train, self.embedding_model, progress_callback, 74, 82
        )
        X_test_vec = self._document_vectors(
            X_test, self.embedding_model, progress_callback, 82, 85
        )
        return X_train_vec, X_test_vec

    @staticmethod
    def _document_vectors(texts, model, progress_callback=None,
                          progress_start=0, progress_end=100):
        vectors = []
        progress_step = max(1, len(texts) // 20)
        for index, text in enumerate(texts, start=1):
            token_vectors = [
                model.wv[token] for token in str(text).split()
                if token in model.wv
            ]
            if token_vectors:
                vectors.append(np.mean(token_vectors, axis=0))
            else:
                vectors.append(np.zeros(model.vector_size, dtype=np.float32))
            if index % progress_step == 0 or index == len(texts):
                progress = progress_start + round(
                    index / len(texts) * (progress_end - progress_start)
                )
                TextMiningService._report_progress(
                    progress_callback, progress,
                    f"Menyusun vektor pesan ({index:,}/{len(texts):,})..."
                )
        return np.asarray(vectors, dtype=np.float32)

    @staticmethod
    def _report_progress(progress_callback, percentage, stage):
        if progress_callback:
            progress_callback(max(0, min(100, int(percentage))), stage)

    def train_comparison(self, df, text_column="text", label_column="label",
                         test_size=0.2, random_state=42, dataset_id=None,
                         progress_callback=None):
        self._prepare_comparison_dataset(dataset_id)
        results = {}
        errors = {}
        for method_index, feature_method in enumerate(FEATURE_METHODS):
            method_callback = None
            if progress_callback:
                def method_callback(percentage, stage, index=method_index,
                                   method=feature_method):
                    overall = round((index + percentage / 100) /
                                    len(FEATURE_METHODS) * 100)
                    progress_callback(
                        overall,
                        f"{FEATURE_METHOD_NAMES[method]}: {stage}"
                    )
            try:
                result = self._train_single(
                    df, text_column=text_column, label_column=label_column,
                    test_size=test_size, random_state=random_state,
                    dataset_id=dataset_id, feature_method=feature_method,
                    progress_callback=method_callback
                )
                results[feature_method] = {
                    "metrics": result["metrics"],
                    "training_info": result["training_info"],
                    "evaluation_samples": result["evaluation_samples"]
                }
            except Exception as exc:
                errors[feature_method] = str(exc)
                self._load_model()

        if not results:
            raise RuntimeError(
                "Semua metode gagal dijalankan: " +
                "; ".join(f"{key}: {value}" for key, value in errors.items())
            )

        self.comparison_results = {
            **self.comparison_results,
            **results
        }
        self._save_comparison()
        return {
            "message": "Perbandingan metode selesai.",
            "comparison": results,
            "comparison_errors": errors,
            "metrics": self.metrics,
            "training_info": self.training_info,
            "evaluation_samples": self.evaluation_samples
        }

    def _prepare_comparison_dataset(self, dataset_id):
        previous_dataset_ids = {
            item.get("training_info", {}).get("dataset_id")
            for item in self.comparison_results.values()
        }
        if previous_dataset_ids and previous_dataset_ids != {dataset_id}:
            self.comparison_results = {}

    def _record_comparison(self, feature_method, result):
        self.comparison_results[feature_method] = {
            "metrics": result["metrics"],
            "training_info": result["training_info"],
            "evaluation_samples": result["evaluation_samples"]
        }
        self._save_comparison()

    def _save_comparison(self):
        temporary_path = self.comparison_path + ".tmp"
        with open(temporary_path, "w", encoding="utf-8") as file:
            json.dump(self.comparison_results, file, ensure_ascii=False, indent=2)
        os.replace(temporary_path, self.comparison_path)

    def _load_comparison(self):
        if not os.path.exists(self.comparison_path):
            return
        try:
            with open(self.comparison_path, encoding="utf-8") as file:
                loaded = json.load(file)
            if isinstance(loaded, dict):
                self.comparison_results = loaded
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"File perbandingan model tidak dapat dibaca: {exc}"
            ) from exc

    def _build_evaluation_samples(self, original_texts, X_test, y_test,
                                  predictions, vectors, limit=50,
                                  random_state=42):
        examples = {"spam": [], "ham": []}
        candidates = {"spam": [], "ham": []}
        feature_names = None
        coefficients = None
        positive_label = None
        if self.feature_method == "tfidf":
            feature_names = self.vectorizer.get_feature_names_out()
            coefficients = self.classifier.coef_[0]
            positive_label = str(self.classifier.classes_[1])

        for row_number, (index, actual, prediction) in enumerate(
            zip(X_test.index, y_test, predictions)
        ):
            prediction = str(prediction)
            category = "spam" if prediction == "spam" else "ham"
            candidates[category].append({
                "row_number": row_number,
                "index": index,
                "actual": str(actual),
                "prediction": prediction
            })

        rng = np.random.default_rng(random_state)
        for category, category_candidates in candidates.items():
            incorrect = [
                item for item in category_candidates
                if item["actual"] != item["prediction"]
            ]
            correct = [
                item for item in category_candidates
                if item["actual"] == item["prediction"]
            ]
            rng.shuffle(incorrect)
            rng.shuffle(correct)
            selected = (incorrect + correct)[:limit]

            for item in selected:
                row_number = item["row_number"]
                index = item["index"]
                actual = item["actual"]
                prediction = item["prediction"]
                terms = []
                if self.feature_method == "tfidf":
                    vector = vectors.getrow(row_number)
                    contributions = vector.data * coefficients[vector.indices]
                    direction = 1 if prediction == positive_label else -1
                    supportive = [
                        (int(feature_index), float(contribution * direction))
                        for feature_index, contribution in zip(vector.indices, contributions)
                        if contribution * direction > 0
                    ]
                    supportive.sort(key=lambda item: item[1], reverse=True)
                    terms = [str(feature_names[index]) for index, _ in supportive[:3]]
                    if terms:
                        reason = "Kata/frasa " + ", ".join(f'"{term}"' for term in terms)
                        reason += " menjadi sinyal " + ("spam." if category == "spam" else "tidak spam.")
                    else:
                        reason = "Tidak ada kata/frasa kuat yang cocok; pola keseluruhan teks mendukung kategori ini menurut model."
                else:
                    reason = (
                        "Prediksi ditentukan oleh representasi "
                        + FEATURE_METHOD_NAMES[self.feature_method]
                        + " yang dipelajari LinearSVC."
                    )

                text = str(original_texts.loc[index])
                examples[category].append({
                    "text": text[:500],
                    "text_truncated": len(text) > 500,
                    "actual_label": str(actual),
                    "predicted_label": prediction,
                    "correct": str(actual) == prediction,
                    "reason_terms": terms,
                    "reason": reason
                })

        return examples

    def _load_model(self):
        if os.path.exists(self.model_path):
            artifact = joblib.load(self.model_path)
            self.vectorizer = artifact["vectorizer"]
            self.embedding_model = artifact.get("embedding_model")
            self.classifier = artifact["classifier"]
            self.metrics = artifact.get("metrics")
            self.training_info = artifact.get("training_info")
            self.evaluation_samples = artifact.get("evaluation_samples")
            self.use_stemming = artifact.get("use_stemming", True)
            self.feature_method = artifact.get("feature_method", "tfidf")
            self.embedding_model_name = artifact.get("embedding_model_name")

    def reset(self):
        if os.path.exists(self.model_path):
            os.remove(self.model_path)
        if os.path.exists(self.comparison_path):
            os.remove(self.comparison_path)
        self.vectorizer = None
        self.embedding_model = None
        self.classifier = None
        self.metrics = None
        self.training_info = None
        self.evaluation_samples = None
        self.use_stemming = True
        self.feature_method = "tfidf"
        self.embedding_model_name = None
        self.comparison_results = {}

    def _ensure_model(self):
        if self.classifier is None:
            raise RuntimeError("Model belum tersedia. Lakukan training melalui POST /api/train terlebih dahulu.")
        if self.feature_method == "tfidf" and self.vectorizer is None:
            raise RuntimeError("TF-IDF belum tersedia. Lakukan training model terlebih dahulu.")
        if self.feature_method in ("word2vec", "fasttext") and self.embedding_model is None:
            raise RuntimeError("Embedding belum tersedia. Lakukan training model terlebih dahulu.")

    def _transform_texts(self, texts):
        if self.feature_method == "tfidf":
            return self.vectorizer.transform(texts)
        if self.feature_method in ("word2vec", "fasttext"):
            return self._document_vectors(texts, self.embedding_model)
        raise RuntimeError("Metode fitur model tidak dikenali.")

    def predict(self, text):
        self._ensure_model()
        processed = self.preprocess(text)
        vector = self._transform_texts([processed])
        label = str(self.classifier.predict(vector)[0])
        decision = float(self.classifier.decision_function(vector)[0])
        return {
            "text": text,
            "processed_text": processed,
            "prediction": label,
            "is_spam": label == "spam",
            "decision_score": round(decision, 5)
        }

    def predict_batch(self, texts):
        self._ensure_model()
        processed = [self.preprocess(t) for t in texts]
        vectors = self._transform_texts(processed)
        labels = self.classifier.predict(vectors)
        scores = self.classifier.decision_function(vectors)
        return [
            {
                "text": text,
                "processed_text": clean,
                "prediction": str(label),
                "is_spam": str(label) == "spam",
                "decision_score": round(float(score), 5)
            }
            for text, clean, label, score in zip(texts, processed, labels, scores)
        ]

    def summarize(self, text, ratio=0.3, max_sentences=5):
        if not 0 < ratio <= 1:
            raise ValueError("ratio harus lebih dari 0 dan maksimal 1.")
        if not 1 <= max_sentences <= 20:
            raise ValueError("max_sentences harus antara 1 dan 20.")

        # Pemisahan kalimat sederhana untuk ringkasan ekstraktif.
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        if len(sentences) <= 1:
            return {"summary": text.strip(), "sentences": sentences, "total_sentences": len(sentences)}

        cleaned = [self.preprocess(sentence) for sentence in sentences]
        # Hindari error jika semua kalimat kosong setelah preprocessing.
        if not any(item.strip() for item in cleaned):
            count = max(1, min(max_sentences, int(np.ceil(len(sentences) * ratio))))
            selected = sentences[:count]
            return {"summary": " ".join(selected), "sentences": selected,
                    "total_sentences": len(sentences), "summary_sentences": len(selected)}
        vectorizer = TfidfVectorizer()
        matrix = vectorizer.fit_transform(cleaned)
        # Skor kalimat adalah jumlah bobot TF-IDF; kalimat terpilih dikembalikan sesuai urutan asli.
        scores = np.asarray(matrix.sum(axis=1)).ravel()
        count = max(1, min(max_sentences, int(np.ceil(len(sentences) * ratio))))
        selected = sorted(np.argsort(scores)[-count:].tolist())
        summary_sentences = [sentences[i] for i in selected]
        return {
            "summary": " ".join(summary_sentences),
            "sentences": summary_sentences,
            "total_sentences": len(sentences),
            "summary_sentences": len(summary_sentences)
        }

    def model_info(self):
        return {
            "trained": self.classifier is not None,
            "training_info": self.training_info,
            "metrics": self.metrics,
            "evaluation_samples": self.evaluation_samples,
            "comparison_results": self.comparison_results
        }
