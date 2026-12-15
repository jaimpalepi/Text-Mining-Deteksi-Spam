import io
import os
import tempfile
import unittest

import app as backend
import numpy as np
import pandas as pd
from text_mining import TextMiningService


class DatasetTrainingWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.model_dir = tempfile.TemporaryDirectory()
        self.original_service = backend.service
        backend.service = TextMiningService(model_dir=self.model_dir.name)
        backend.app.config["TESTING"] = True
        self.client = backend.app.test_client()
        self.dataset_id = None

    def test_upload_storage_is_outside_live_server_workspace(self):
        try:
            common_path = os.path.commonpath([backend.BASE_DIR, backend.UPLOAD_DIR])
        except ValueError:
            common_path = None
        self.assertNotEqual(common_path, backend.BASE_DIR)

    def test_training_defaults_to_one_fast_method(self):
        rows = ["Message,Spam/Ham"]
        rows.extend(
            f'"claim your free prize offer {index}","spam"'
            for index in range(20)
        )
        rows.extend(
            f'"team meeting project discussion {index}","ham"'
            for index in range(20)
        )
        upload = self.client.post(
            "/api/dataset/preview",
            data={"file": (io.BytesIO("\n".join(rows).encode("utf-8")), "single.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(upload.status_code, 200)
        self.dataset_id = upload.get_json()["dataset_id"]

        training = self.client.post(
            "/api/train",
            data={
                "dataset_id": self.dataset_id,
                "text_column": "Message",
                "label_column": "Spam/Ham",
                "progress_id": "c" * 32,
            },
        )

        self.assertEqual(training.status_code, 200)
        result = training.get_json()
        self.assertNotIn("comparison", result)
        self.assertEqual(result["training_info"]["feature_method"], "tfidf")
        model_info = self.client.get("/api/model/info").get_json()
        self.assertEqual(set(model_info["comparison_results"]), {"tfidf"})
        progress = self.client.get("/api/train/progress/" + "c" * 32).get_json()
        self.assertEqual(progress["status"], "completed")
        self.assertEqual(progress["progress"], 100)

    def test_training_reports_progress_stages(self):
        rows = []
        rows.extend(
            (f"claim free prize offer {index}", "spam")
            for index in range(20)
        )
        rows.extend(
            (f"team meeting project discussion {index}", "ham")
            for index in range(20)
        )
        df = pd.DataFrame(rows, columns=["Message", "Spam/Ham"])
        progress_events = []

        backend.service.train(
            df,
            text_column="Message",
            label_column="Spam/Ham",
            dataset_id="d" * 32,
            feature_method="tfidf",
            progress_callback=lambda percentage, stage:
                progress_events.append((percentage, stage)),
        )

        percentages = [percentage for percentage, _ in progress_events]
        self.assertGreater(len(progress_events), 5)
        self.assertEqual(percentages, sorted(percentages))
        self.assertEqual(percentages[-1], 100)
        self.assertTrue(any("Preprocessing" in stage for _, stage in progress_events))
        self.assertTrue(any("LinearSVC" in stage for _, stage in progress_events))

    def tearDown(self):
        backend.service = self.original_service
        if self.dataset_id:
            path = os.path.join(backend.UPLOAD_DIR, self.dataset_id + ".csv")
            if os.path.exists(path):
                os.remove(path)
        self.model_dir.cleanup()

    def test_evaluation_samples_prioritize_random_incorrect_examples(self):
        backend.service.feature_method = "word2vec"
        original_texts = pd.Series(
            ["ham one", "ham two", "spam one", "spam two"],
            index=[10, 11, 12, 13]
        )
        X_test = pd.Series(["ham one", "ham two", "spam one", "spam two"],
                           index=[10, 11, 12, 13])
        y_test = pd.Series(["ham", "ham", "spam", "spam"],
                           index=[10, 11, 12, 13])
        predictions = np.array(["spam", "spam", "spam", "spam"])

        examples = backend.service._build_evaluation_samples(
            original_texts, X_test, y_test, predictions,
            np.zeros((4, 100), dtype=np.float32),
            limit=3,
            random_state=42
        )

        spam_examples = examples["spam"]
        self.assertEqual(len(spam_examples), 3)
        self.assertEqual(
            sum(not item["correct"] for item in spam_examples),
            2
        )
        self.assertTrue(all(
            item["actual_label"] == "ham"
            for item in spam_examples
            if not item["correct"]
        ))

    def test_upload_training_and_evaluation_examples(self):
        rows = ["Message,Spam/Ham"]
        rows.extend(
            f'"You are a winner claim your free prize offer number {index}","spam"'
            for index in range(20)
        )
        rows.extend(
            f'"The team meeting is scheduled for project discussion number {index}","ham"'
            for index in range(20)
        )
        rows.extend([
            '"!!!","spam"',
            '"???","spam"',
            '"---","ham"',
            '"...","ham"',
        ])
        csv_file = io.BytesIO("\n".join(rows).encode("utf-8"))

        preview_response = self.client.post(
            "/api/dataset/preview",
            data={
                "file": (csv_file, "workflow.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(preview_response.status_code, 200)
        preview = preview_response.get_json()
        self.dataset_id = preview["dataset_id"]
        self.assertIn("Message", preview["columns"])
        self.assertTrue(preview["raw_sample"])
        self.assertEqual(preview["text_column"], "Message")
        self.assertEqual(preview["label_column"], "Spam/Ham")
        self.assertEqual(len(preview["processed_sample"]), 8)

        invalid_columns = self.client.post(
            "/api/dataset/preview",
            data={
                "dataset_id": self.dataset_id,
                "filename": "workflow.csv",
                "text_column": "Missing",
                "label_column": "Spam/Ham",
            },
        )
        self.assertEqual(invalid_columns.status_code, 400)
        self.assertTrue(os.path.exists(
            os.path.join(backend.UPLOAD_DIR, self.dataset_id + ".csv")
        ))

        selected_columns = self.client.post(
            "/api/dataset/preview",
            data={
                "dataset_id": self.dataset_id,
                "filename": "workflow.csv",
                "text_column": "Message",
                "label_column": "Spam/Ham",
            },
        )
        self.assertEqual(selected_columns.status_code, 200)
        self.assertEqual(len(selected_columns.get_json()["processed_sample"]), 8)

        training_response = self.client.post(
            "/api/train",
            data={
                "dataset_id": self.dataset_id,
                "text_column": "Message",
                "label_column": "Spam/Ham",
                "test_size": "0.2",
                "random_state": "42",
                "feature_method": "all",
            },
        )
        self.assertEqual(training_response.status_code, 200)
        training = training_response.get_json()
        self.assertEqual(training["training_info"]["total_data"], 40)
        self.assertEqual(training["training_info"]["removed_data"], 4)
        self.assertEqual(training["training_info"]["train_data"], 32)
        self.assertEqual(training["training_info"]["test_data"], 8)
        self.assertEqual(training["training_info"]["train_percentage"], 0.8)
        self.assertEqual(training["training_info"]["test_percentage"], 0.2)
        self.assertEqual(
            set(training["comparison"]),
            {"tfidf", "word2vec", "fasttext"}
        )

        examples = training["evaluation_samples"]
        self.assertLessEqual(len(examples["spam"]), 50)
        self.assertLessEqual(len(examples["ham"]), 50)
        self.assertTrue(all(item["reason"] for group in examples.values() for item in group))
        tfidf_examples = training["comparison"]["tfidf"]["evaluation_samples"]
        self.assertTrue(any(
            item["reason_terms"]
            for group in tfidf_examples.values()
            for item in group
        ))

        model_info = self.client.get("/api/model/info").get_json()
        self.assertEqual(model_info["evaluation_samples"], examples)
        self.assertEqual(
            set(model_info["comparison_results"]),
            {"tfidf", "word2vec", "fasttext"}
        )

        reset_response = self.client.post(
            "/api/dataset/reset",
            json={"dataset_id": self.dataset_id},
        )
        self.assertEqual(reset_response.status_code, 200)
        self.assertFalse(self.client.get("/api/model/info").get_json()["trained"])
        self.assertFalse(os.path.exists(backend.service.model_path))
        self.assertFalse(os.path.exists(
            os.path.join(backend.UPLOAD_DIR, self.dataset_id + ".csv")
        ))

    def test_wide_dataset_preview_is_bounded_and_keeps_selected_columns(self):
        columns = [f"feature_{index}" for index in range(20)] + ["Message", "Class"]
        rows = [",".join(columns)]
        rows.append(",".join([str(index) for index in range(20)] + ["spam offer", "spam"]))
        rows.append(",".join([str(index) for index in range(20)] + ["team meeting", "ham"]))
        csv_file = io.BytesIO("\n".join(rows).encode("utf-8"))

        upload_response = self.client.post(
            "/api/dataset/preview",
            data={"file": (csv_file, "wide.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(upload_response.status_code, 200)
        upload = upload_response.get_json()
        self.dataset_id = upload["dataset_id"]
        self.assertEqual(len(upload["columns"]), 22)
        self.assertEqual(upload["text_column"], "Message")
        self.assertEqual(upload["label_column"], "Class")
        self.assertTrue(upload["preview_columns_truncated"])
        self.assertEqual(len(upload["raw_sample"][0]), 12)

        selected_response = self.client.post(
            "/api/dataset/preview",
            data={
                "dataset_id": self.dataset_id,
                "filename": "wide.csv",
                "text_column": "Message",
                "label_column": "Class",
            },
        )
        self.assertEqual(selected_response.status_code, 200)
        selected = selected_response.get_json()
        self.assertIn("Message", selected["preview_columns"])
        self.assertIn("Class", selected["preview_columns"])
        self.assertEqual(len(selected["raw_sample"][0]), 14)

    def test_indonesian_column_names_are_inferred(self):
        csv_file = io.BytesIO(
            "Kategori,Pesan\n"
            "spam,\"Penawaran hadiah gratis klik sekarang\"\n"
            "ham,\"Rapat proyek dijadwalkan besok\"\n".encode("utf-8")
        )

        response = self.client.post(
            "/api/dataset/preview",
            data={"file": (csv_file, "indonesian.csv")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        preview = response.get_json()
        self.dataset_id = preview["dataset_id"]
        self.assertEqual(preview["text_column"], "Pesan")
        self.assertEqual(preview["label_column"], "Kategori")


if __name__ == "__main__":
    unittest.main()
