import os
import re
import string
import joblib
import numpy as np
import pandas as pd
from collections import Counter
from functools import lru_cache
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


class TextMiningService:
    def __init__(self, model_dir="models"):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.model_path = os.path.join(model_dir, "spam_model.joblib")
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
        self.classifier = None
        self.metrics = None
        self.training_info = None
        self.evaluation_samples = None
        self.use_stemming = True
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
              test_size=0.2, random_state=42, dataset_id=None):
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

        if len(data) < 10:
            raise ValueError("Dataset terlalu kecil. Sediakan minimal 10 baris berlabel spam/ham.")
        if data[label_column].nunique() != 2:
            raise ValueError("Dataset harus memiliki dua kelas: spam dan ham.")
        if data[label_column].value_counts().min() < 2:
            raise ValueError("Setiap kelas minimal harus memiliki 2 data.")

        self.use_stemming = self._should_use_stemming(data[text_column])
        X = data[text_column].map(self.preprocess)
        y = data[label_column]
        if X.str.strip().eq("").any():
            keep = X.str.strip().ne("")
            X, y = X[keep], y[keep]
        if y.value_counts().min() < 2:
            raise ValueError("Data setelah preprocessing tidak cukup untuk kedua kelas.")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), max_features=10000, sublinear_tf=True
        )
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)

        self.classifier = LinearSVC(class_weight="balanced", random_state=random_state)
        self.classifier.fit(X_train_vec, y_train)
        predictions = self.classifier.predict(X_test_vec)
        self.evaluation_samples = self._build_evaluation_samples(
            data[text_column], X_test, y_test, predictions, X_test_vec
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
            "total_data": int(len(data)),
            "train_data": int(len(X_train)),
            "test_data": int(len(X_test)),
            "train_percentage": round(len(X_train) / len(data), 4),
            "test_percentage": round(len(X_test) / len(data), 4),
            "dataset_id": dataset_id,
            "class_distribution": {
                str(k): int(v) for k, v in y.value_counts().items()
            },
            "text_column": text_column,
            "label_column": label_column,
            "algorithm": "LinearSVC",
            "vectorizer": "TF-IDF (unigram + bigram)",
            "stemming": "Sastrawi" if self.use_stemming else "skipped for English-dominant data"
        }
        joblib.dump({
            "vectorizer": self.vectorizer,
            "classifier": self.classifier,
            "metrics": self.metrics,
            "training_info": self.training_info,
            "evaluation_samples": self.evaluation_samples,
            "use_stemming": self.use_stemming
        }, self.model_path)
        return {"message": "Training berhasil.", "metrics": self.metrics,
                "training_info": self.training_info,
                "evaluation_samples": self.evaluation_samples}

    def _build_evaluation_samples(self, original_texts, X_test, y_test, predictions, vectors, limit=50):
        examples = {"spam": [], "ham": []}
        feature_names = self.vectorizer.get_feature_names_out()
        coefficients = self.classifier.coef_[0]
        positive_label = str(self.classifier.classes_[1])

        for row_number, (index, actual, prediction) in enumerate(
            zip(X_test.index, y_test, predictions)
        ):
            prediction = str(prediction)
            category = "spam" if prediction == "spam" else "ham"
            if len(examples[category]) >= limit:
                continue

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
            self.classifier = artifact["classifier"]
            self.metrics = artifact.get("metrics")
            self.training_info = artifact.get("training_info")
            self.evaluation_samples = artifact.get("evaluation_samples")
            self.use_stemming = artifact.get("use_stemming", True)

    def reset(self):
        if os.path.exists(self.model_path):
            os.remove(self.model_path)
        self.vectorizer = None
        self.classifier = None
        self.metrics = None
        self.training_info = None
        self.evaluation_samples = None
        self.use_stemming = True

    def _ensure_model(self):
        if self.vectorizer is None or self.classifier is None:
            raise RuntimeError("Model belum tersedia. Lakukan training melalui POST /api/train terlebih dahulu.")

    def predict(self, text):
        self._ensure_model()
        processed = self.preprocess(text)
        vector = self.vectorizer.transform([processed])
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
        vectors = self.vectorizer.transform(processed)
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
            "evaluation_samples": self.evaluation_samples
        }
