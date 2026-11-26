import io
import tempfile
import zipfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from werkzeug.datastructures import FileStorage
from PIL import Image

from src.dataset_io import inspect_dataset_upload, read_tabular_upload
from src.reinforcement import bounded_int, train_q_learning
from src.unsupervised import run_unsupervised
import src.app as app_module


class UnsupervisedWorkflowTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.data = pd.DataFrame({
            "x": np.r_[rng.normal(-3, .2, 20), rng.normal(3, .2, 20)],
            "y": np.r_[rng.normal(-3, .2, 20), rng.normal(3, .2, 20)],
            "group": ["left"] * 20 + ["right"] * 20,
        })
        self.data.loc[len(self.data)] = [20, 20, "outlier"]

    def test_supported_clustering_algorithms_return_scores_and_plot_data(self):
        for algorithm in ("kmeans", "dbscan", "agglomerative", "gaussian_mixture"):
            with self.subTest(algorithm=algorithm):
                result = run_unsupervised(self.data, "clustering", algorithm, {"n_clusters": "2", "min_samples": "2"})
                self.assertEqual(result["metrics"]["clusters_found"], 2)
                self.assertTrue(result["plot_points"])

    def test_pca_and_tsne_return_embedding_results(self):
        for algorithm in ("pca", "tsne"):
            with self.subTest(algorithm=algorithm):
                result = run_unsupervised(self.data, "dimensionality_reduction", algorithm, {"perplexity": "5"})
                self.assertEqual(len(result["plot_points"]), len(self.data))
                self.assertTrue(result["metrics"])

    def test_anomaly_estimators_report_outliers(self):
        for algorithm in ("isolation_forest", "local_outlier_factor", "one_class_svm"):
            with self.subTest(algorithm=algorithm):
                result = run_unsupervised(self.data, "anomaly_detection", algorithm, {"contamination": ".1"})
                self.assertGreaterEqual(result["metrics"]["anomaly_rows"], 0)
                self.assertIn("score_median", result["metrics"])
                self.assertEqual(len(result["plot_points"]), len(self.data))


class DatasetUploadTests(unittest.TestCase):
    def test_csv_and_single_csv_zip_can_be_read(self):
        csv_bytes = b"a,b\n1,x\n2,y\n"
        direct = read_tabular_upload(FileStorage(stream=io.BytesIO(csv_bytes), filename="data.csv"))
        archive_io = io.BytesIO()
        with zipfile.ZipFile(archive_io, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("table.csv", csv_bytes)
        zipped = read_tabular_upload(FileStorage(stream=io.BytesIO(archive_io.getvalue()), filename="data.zip"))
        self.assertEqual(direct.shape, zipped.shape)
        self.assertEqual(direct.to_dict(), zipped.to_dict())

    def test_zip_traversal_and_multiple_tables_are_rejected(self):
        for members in ({"../evil.csv": b"x\n1\n"}, {"one.csv": b"x\n1\n", "two.csv": b"x\n2\n"}):
            archive_io = io.BytesIO()
            with zipfile.ZipFile(archive_io, "w") as archive:
                for name, value in members.items():
                    archive.writestr(name, value)
            with self.subTest(members=list(members)), self.assertRaises(ValueError):
                read_tabular_upload(FileStorage(stream=io.BytesIO(archive_io.getvalue()), filename="data.zip"))

    def test_dataset_preview_converts_missing_cells_to_null(self):
        result = inspect_dataset_upload(FileStorage(stream=io.BytesIO(b"a,b\n1,\n2,3\n"), filename="data.csv"), "tabular")
        self.assertIsNone(result["preview"][0]["b"])

    def test_image_zip_checks_class_folders_and_sample_image(self):
        image_buffer = io.BytesIO()
        Image.new("RGB", (3, 3), "green").save(image_buffer, format="PNG")
        image_bytes = image_buffer.getvalue()
        archive_io = io.BytesIO()
        with zipfile.ZipFile(archive_io, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("dataset/healthy/a.png", image_bytes)
            archive.writestr("dataset/diseased/b.png", image_bytes)
        result = inspect_dataset_upload(FileStorage(stream=io.BytesIO(archive_io.getvalue()), filename="images.zip"), "image")
        self.assertEqual(result["image_dataset"]["file_count"], 2)
        self.assertEqual(set(result["image_dataset"]["class_counts"]), {"diseased", "healthy"})


class TinyEnv:
    class Space:
        n = 2

    observation_space = Space()
    action_space = Space()
    spec = type("Spec", (), {"max_episode_steps": 3})()

    def reset(self, seed=None):
        self.state = 0
        return 0, {}

    def step(self, action):
        if action == 1:
            return 1, 1.0, True, False, {}
        return 0, 0.0, False, True, {}


class ReinforcementWorkflowTests(unittest.TestCase):
    def test_q_learning_trains_and_evaluates_discrete_environment(self):
        result = train_q_learning(TinyEnv(), episodes=25, evaluation_episodes=10, seed=3)
        self.assertEqual(result["q_table"].shape, (2, 2))
        self.assertEqual(len(result["training_returns"]), 25)
        self.assertEqual(len(result["evaluation_returns"]), 10)
        self.assertGreater(result["successes"], 0)

    def test_episode_limits_are_enforced(self):
        with self.assertRaises(ValueError):
            bounded_int("5001", "Training episodes", 10, 5000)

    def test_training_route_saves_agent_and_report(self):
        fake_result = {
            "q_table": [[0.0, 1.0], [0.0, 0.0]], "training_returns": [0.0, 1.0],
            "evaluation_returns": [1.0] * 10, "episode_lengths": [2] * 10,
            "worker_seconds": 0.02,
            "summary": {"environment": "FrozenLake-v1", "map_size": "4x4", "random_slippery": True,
                        "training_episodes": 10, "evaluation_episodes": 10, "success_rate": 1.0,
                        "mean_return": 1.0, "mean_episode_length": 2.0},
        }
        with tempfile.TemporaryDirectory() as directory:
            model_dir, report_dir = Path(directory, "models"), Path(directory, "reports")
            with (mock.patch.object(app_module, "RL_MODEL_DIR", model_dir),
                  mock.patch.object(app_module, "RL_REPORT_DIR", report_dir),
                  mock.patch.object(app_module, "run_isolated_gym", return_value=fake_result)):
                response = app_module.app.test_client().post("/train/reinforcement", data={
                    "environment": "FrozenLake-v1", "map_size": "4x4", "slippery": "true",
                    "episodes": "10", "evaluation_episodes": "10", "seed": "4",
                    "learning_rate": ".8", "discount": ".95", "epsilon": "1",
                    "epsilon_min": ".05", "epsilon_decay": ".995",
                })
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"Evaluation results", response.data)
                self.assertIn(b"Saved agents", response.data)
                self.assertEqual(len(list(model_dir.glob("*.npz"))), 1)


if __name__ == "__main__":
    unittest.main()
