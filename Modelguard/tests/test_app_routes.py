import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score

import src.app as app_module
from src.app import app
from src.model_registry import build_model_registry


class ExistingRouteRegressionTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_existing_workspaces_still_render(self):
        for path in ("/", "/check", "/models/upload", "/train"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)

    def test_dashboard_and_saved_reports_page_render(self):
        home = self.client.get("/")
        reports = self.client.get("/reports")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b"Your ML Models. Tested and Trained.", home.data)
        self.assertIn(b"Search models, tasks, datasets", home.data)
        self.assertIn(b"Upload Model", home.data)
        self.assertIn(b"Make Prediction", home.data)
        self.assertEqual(home.data.count(b"href=\"/train\""), 1)
        self.assertEqual(home.data.count(b">Train a Model</a>"), 1)
        self.assertEqual(reports.status_code, 200)
        self.assertIn(b"Reports", reports.data)

    def test_explanation_and_documentation_pages_render(self):
        explanation = self.client.get("/explain")
        documentation = self.client.get("/documentation")
        self.assertEqual(explanation.status_code, 200)
        self.assertIn(b"Explain a prediction", explanation.data)
        self.assertEqual(documentation.status_code, 200)
        self.assertIn(b"Documentation", documentation.data)

    def test_saved_explanation_route_loads_only_valid_saved_run_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            report_dir = Path(directory)
            run_id = "a" * 12
            report_dir.joinpath(f"{run_id}.json").write_text(json.dumps({
                "run_id": run_id,
                "model_name": "Local test model",
                "model_profile": {"task_label": "Classification"},
                "selected_prediction": "positive",
                "selected_row": 1,
                "explainability": {"local_method": "One-feature sensitivity"},
            }), encoding="utf-8")
            with patch.object(app_module, "WORKFLOW_REPORT_DIR", report_dir):
                response = self.client.get(f"/explain/{run_id}")
                invalid = self.client.get("/explain/../secret")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Why this prediction?", response.data)
        self.assertEqual(invalid.status_code, 404)

    def test_training_selection_and_category_links(self):
        response = self.client.get("/train")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Choose a learning type", response.data)
        self.assertIn(b"/train/supervised", response.data)
        self.assertIn(b"/train/unsupervised", response.data)
        self.assertIn(b"/train/reinforcement", response.data)

        supervised = self.client.get("/train/supervised")
        self.assertEqual(supervised.status_code, 200)
        self.assertIn(b"/train/tabular?task=classification", supervised.data)
        self.assertIn(b"/train/tabular?task=regression", supervised.data)
        unsupervised = self.client.get("/train/unsupervised")
        self.assertEqual(unsupervised.status_code, 200)
        self.assertIn(b"Configure clustering", unsupervised.data)
        reinforcement = self.client.get("/train/reinforcement")
        self.assertEqual(reinforcement.status_code, 200)
        self.assertIn(b"Train and evaluate", reinforcement.data)
        self.assertIn(b"FrozenLake-v1", reinforcement.data)

    def test_selected_training_task_opens_existing_tabular_form(self):
        response = self.client.get("/train/tabular?task=classification")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'<option value="classification" selected', response.data)
        self.assertIn(b"Inspect dataset", response.data)

    def test_dataset_navigation_has_real_supported_workflow_links(self):
        response = self.client.get("/datasets")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Continue to tabular training", response.data)
        self.assertIn(b"/image-test", response.data)

    def test_tabular_training_still_runs_from_its_new_route(self):
        rows = ["feature,target"] + [f"{index},{'yes' if index % 2 else 'no'}" for index in range(1, 21)]
        csv_data = ("\n".join(rows) + "\n").encode()
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory, "models")
            report_dir = Path(directory, "reports")
            with patch.object(app_module, "TRAINING_MODEL_DIR", model_dir), \
                 patch.object(app_module, "TRAINING_RUN_DIR", report_dir):
                response = self.client.post(
                    "/train/tabular",
                    data={"dataset": (io.BytesIO(csv_data), "sample.csv"),
                          "task": "classification", "target": "target", "algorithm": "logistic"},
                    content_type="multipart/form-data",
                    follow_redirects=True,
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"TRAINING COMPLETE", response.data)
                self.assertIn("/train/results/", response.request.path)
                model_files = list(model_dir.glob("*.joblib"))
                report_files = list(report_dir.glob("[a-f0-9]*.json"))
                prediction_files = list(report_dir.glob("*_predictions.csv"))
                self.assertEqual((len(model_files), len(report_files), len(prediction_files)), (1, 1, 1))
                report = json.loads(report_files[0].read_text(encoding="utf-8"))
                predictions = pd.read_csv(prediction_files[0])
                self.assertEqual(report["metrics"]["accuracy"], round(float(accuracy_score(
                    predictions["actual"], predictions["predicted"])), 4))
                artifact = joblib.load(model_files[0])
                self.assertEqual(len(artifact.predict(pd.DataFrame({"feature": [2, 4]}))), 2)

    def test_regression_metrics_and_invalid_target_are_real_and_clear(self):
        rows = ["feature,target"] + [f"{index},{3 * index + 2}" for index in range(1, 31)]
        csv_data = ("\n".join(rows) + "\n").encode()
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory, "models")
            report_dir = Path(directory, "reports")
            with patch.object(app_module, "TRAINING_MODEL_DIR", model_dir), \
                 patch.object(app_module, "TRAINING_RUN_DIR", report_dir):
                response = self.client.post(
                    "/train/tabular",
                    data={"dataset": (io.BytesIO(csv_data), "regression.csv"),
                          "task": "regression", "target": "target", "algorithm": "linear"},
                    content_type="multipart/form-data", follow_redirects=True)
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"TRAINING COMPLETE", response.data)
                report_path = next(report_dir.glob("[a-f0-9]*.json"))
                report = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertTrue({"mae", "rmse", "r2"}.issubset(report["metrics"]))

                invalid = self.client.post(
                    "/train/tabular",
                    data={"dataset": (io.BytesIO(b"feature,target\n1,low\n2,high\n3,low\n4,high\n5,low\n6,high\n7,low\n8,high\n9,low\n10,high\n"), "invalid.csv"),
                          "task": "regression", "target": "target", "algorithm": "linear"},
                    content_type="multipart/form-data")
                self.assertEqual(invalid.status_code, 200)
                self.assertIn(b"Regression requires a numerical target column", invalid.data)

    def test_training_parameters_are_validated_for_the_selected_algorithm_only(self):
        regression = app_module.make_training_estimator(
            "regression", "random_forest", {"learning_rate": "not-a-number"})
        classification = app_module.make_training_estimator(
            "classification", "random_forest", {"learning_rate": "2", "n_estimators": "20"})
        self.assertIsInstance(regression, app_module.RandomForestRegressor)
        self.assertIsInstance(classification, app_module.RandomForestClassifier)
        numeric_data = pd.DataFrame({"feature": range(30), "target": [value * 2 + 1 for value in range(30)]})
        class_data = pd.DataFrame({"feature": range(30), "target": ["yes" if value % 2 else "no" for value in range(30)]})
        _, regression_report, _ = app_module.train_dataset(
            numeric_data, "target", "regression", "random_forest", {"learning_rate": "invalid"})
        _, classification_report, _ = app_module.train_dataset(
            class_data, "target", "classification", "random_forest", {"learning_rate": "2"})
        self.assertEqual(regression_report["task"], "regression")
        self.assertEqual(classification_report["task"], "classification")

        boosting = app_module.make_training_estimator(
            "regression", "gradient_boosting", {"learning_rate": ".2", "n_estimators": "20"})
        self.assertIsInstance(boosting, app_module.GradientBoostingRegressor)
        self.assertEqual(boosting.learning_rate, .2)
        with self.assertRaisesRegex(ValueError, "Learning rate must be between 1e-05 and 1"):
            app_module.make_training_estimator(
                "regression", "gradient_boosting", {"learning_rate": "2"})

    def test_beginner_training_ignores_invalid_hidden_estimator_values(self):
        rows = ["feature,target"] + [f"{index},{index * 3 + 2}" for index in range(1, 21)]
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory, "models")
            report_dir = Path(directory, "reports")
            with patch.object(app_module, "TRAINING_MODEL_DIR", model_dir), \
                 patch.object(app_module, "TRAINING_RUN_DIR", report_dir):
                response = self.client.post(
                    "/train/tabular",
                    data={"dataset": (io.BytesIO(("\n".join(rows) + "\n").encode()), "beginner.csv"),
                          "mode": "beginner", "task": "regression", "target": "target",
                          "algorithm": "random_forest", "learning_rate": "invalid", "n_estimators": "bad"},
                    content_type="multipart/form-data", follow_redirects=True)
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"TRAINING COMPLETE", response.data)
                report = json.loads(next(report_dir.glob("[a-f0-9]*.json")).read_text(encoding="utf-8"))
                self.assertEqual(report["algorithm"], "random_forest")

                advanced_forest = self.client.post(
                    "/train/tabular",
                    data={"dataset": (io.BytesIO(("\n".join(rows) + "\n").encode()), "advanced_forest.csv"),
                          "mode": "advanced", "task": "regression", "target": "target",
                          "algorithm": "random_forest", "learning_rate": "invalid", "n_estimators": "20"},
                    content_type="multipart/form-data", follow_redirects=True)
                self.assertIn(b"TRAINING COMPLETE", advanced_forest.data)

                invalid_advanced = self.client.post(
                    "/train/tabular",
                    data={"dataset": (io.BytesIO(("\n".join(rows) + "\n").encode()), "advanced.csv"),
                          "mode": "advanced", "task": "regression", "target": "target",
                          "algorithm": "gradient_boosting", "learning_rate": "2"},
                    content_type="multipart/form-data")
                self.assertIn(b"Learning rate must be between 1e-05 and 1", invalid_advanced.data)

    def test_clustering_route_saves_estimator_report_and_assignments(self):
        rows = ["x,y"]
        for index in range(20):
            center = -4 if index < 10 else 4
            rows.append(f"{center + index / 100},{center - index / 100}")
        csv_data = ("\n".join(rows) + "\n").encode()
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory, "models")
            report_dir = Path(directory, "reports")
            with patch.object(app_module, "TRAINING_MODEL_DIR", model_dir), \
                 patch.object(app_module, "TRAINING_RUN_DIR", report_dir):
                response = self.client.post(
                    "/train/tabular",
                    data={"dataset": (io.BytesIO(csv_data), "clusters.csv"),
                          "task": "clustering", "algorithm": "kmeans", "n_clusters": "2"},
                    content_type="multipart/form-data", follow_redirects=True)
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"TRAINING COMPLETE", response.data)
                report_path = next(report_dir.glob("[a-f0-9]*.json"))
                prediction_path = next(report_dir.glob("*_predictions.csv"))
                report = json.loads(report_path.read_text(encoding="utf-8"))
                assignments = pd.read_csv(prediction_path)
                self.assertEqual(report["task"], "clustering")
                self.assertEqual(report["metrics"]["clusters_found"], 2)
                self.assertIn("cluster", assignments.columns)
                self.assertEqual(len(assignments), 20)
                self.assertEqual(len(list(model_dir.glob("*.joblib"))), 1)

    def test_csv_training_preview_still_accepts_csv_upload(self):
        response = self.client.post(
            "/train/preview",
            data={"dataset": (io.BytesIO(b"feature,target\n1,0\n2,1\n3,0\n"), "sample.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["rows"], 3)

    def test_model_check_route_still_returns_validation_message(self):
        response = self.client.post("/check", data={})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Could not check model", response.data)

    def test_upload_model_validates_supported_prediction_interface(self):
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(n_estimators=2, random_state=3).fit(
            pd.DataFrame({"feature": [0, 1, 2, 3]}), ["no", "no", "yes", "yes"]
        )
        with patch.object(app_module, "load_existing_model", return_value=(
                model, {"model_type": "Test model"})):
            response = self.client.post(
                "/models/upload",
                data={"model_file": (io.BytesIO(b"validated by adapter"), "model.onnx")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Model loaded successfully", response.data)
        self.assertIn(b"Classification", response.data)
        self.assertIn(b"Continue to prediction and explanation", response.data)

    def test_upload_model_rejects_pickle_without_deserializing_it(self):
        response = self.client.post(
            "/models/upload",
            data={"model_file": (io.BytesIO(b"not a model"), "untrusted.joblib")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"will not deserialize it", response.data)

    def test_upload_model_routes_image_shaped_models_to_image_workflow(self):
        image_model = type("ImageClassifier", (), {
            "input_shape": (None, 224, 224, 3),
            "predict": lambda self, values: values,
        })()
        with patch.object(app_module, "load_existing_model", return_value=(
                image_model, {"model_type": "Test image model"})):
            response = self.client.post(
                "/models/upload",
                data={"model_file": (io.BytesIO(b"model"), "image.keras")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Use the image-testing workflow", response.data)

    def test_registry_lists_only_present_modelguard_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "abc123def456.joblib").write_bytes(b"internal artifact")
            runs = [
                {"run_id": "abc123def456", "task": "classification", "algorithm": "random_forest",
                 "features": ["size", "colour"], "created_at": "today", "rows": 20,
                 "train_rows": 16, "test_rows": 4, "metrics": {"accuracy": 0.75}},
                {"run_id": "def456abc123", "task": "regression", "algorithm": "linear",
                 "features": ["size"]},
                {"run_id": "../unsafe", "task": "classification", "algorithm": "linear"},
            ]
            entries = build_model_registry(runs, directory)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["paradigm"], "supervised learning")
        self.assertEqual(entries[0]["input_features"], ["size", "colour"])
        self.assertIn("not recorded", entries[0]["class_labels"].lower())
        self.assertTrue(any("does not deserialize" in item for item in entries[0]["limitations"]))

    def test_registry_route_renders_empty_state_and_training_link(self):
        with patch.object(app_module, "recent_training_runs", return_value=[]):
            response = self.client.get("/registry")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"No registered models yet", response.data)
        self.assertIn(b"/train", response.data)


if __name__ == "__main__":
    unittest.main()
