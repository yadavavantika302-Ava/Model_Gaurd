import io
import importlib.util
import json
import os
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from werkzeug.datastructures import FileStorage

from src import image_testing, image_training
from src.app import app


def png_bytes(color):
    output = io.BytesIO()
    Image.new("RGB", (12, 10), color).save(output, format="PNG")
    return output.getvalue()


def archive(files):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zipped:
        for name, payload in files.items():
            zipped.writestr(name, payload)
    return output.getvalue()


class ImageDatasetPreparationTests(unittest.TestCase):
    def _classwise_upload(self):
        entries = {}
        for name, color in (("Building", "gray"), ("Grass", "green")):
            for index in range(10):
                entries[f"dataset/{name}/{index}.png"] = png_bytes(color)
        return FileStorage(stream=io.BytesIO(archive(entries)), filename="images.zip")

    def test_classwise_zip_is_split_and_counts_are_real(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            image_training, "IMAGE_DATASET_DIR", Path(temporary) / "datasets"
        ):
            profile = image_training.prepare_image_dataset(self._classwise_upload(), .2, .1, seed=4)
            self.assertEqual(profile["class_names"], ["Building", "Grass"])
            self.assertEqual(profile["totals"], {"train": 14, "validation": 4, "test": 2})
            self.assertTrue((Path(temporary) / "datasets" / profile["dataset_id"] / "train" / "Building").is_dir())
            self.assertEqual(profile["class_mapping"], {"Building": 0, "Grass": 1})

    def test_preassigned_train_validation_test_are_preserved(self):
        entries = {}
        for split, count in (("train", 3), ("validation", 2), ("test", 1)):
            for class_name, color in (("Building", "gray"), ("Grass", "green")):
                for index in range(count):
                    entries[f"dataset/{split}/{class_name}/{index}.png"] = png_bytes(color)
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            image_training, "IMAGE_DATASET_DIR", Path(temporary) / "datasets"
        ):
            profile = image_training.prepare_image_dataset(
                FileStorage(stream=io.BytesIO(archive(entries)), filename="split.zip"), .1, .1
            )
            self.assertEqual(profile["totals"], {"train": 6, "validation": 4, "test": 2})
            self.assertIn("Provided train/validation/test", profile["split_source"])

    def test_zip_traversal_and_corrupt_images_are_rejected(self):
        traversal = archive({"../Building/image.png": png_bytes("red"), "Grass/image.png": png_bytes("green")})
        with self.assertRaisesRegex(ValueError, "unsafe path"):
            image_training.prepare_image_dataset(FileStorage(stream=io.BytesIO(traversal), filename="bad.zip"))
        corrupt_entries = {"Building/a.png": b"not an image", "Grass/a.png": png_bytes("green")}
        for index in range(1, 4):
            corrupt_entries[f"Building/{index}.png"] = png_bytes("gray")
            corrupt_entries[f"Grass/{index}.png"] = png_bytes("green")
        corrupt = archive(corrupt_entries)
        with self.assertRaisesRegex(ValueError, "Could not decode image"):
            image_training.prepare_image_dataset(FileStorage(stream=io.BytesIO(corrupt), filename="bad.zip"), .2, .1)

    def test_dataset_needs_two_classes_and_validation_images(self):
        one_class = archive({f"Only/{i}.png": png_bytes("red") for i in range(4)})
        with self.assertRaisesRegex(ValueError, "at least two class folders"):
            image_training.prepare_image_dataset(FileStorage(stream=io.BytesIO(one_class), filename="one.zip"))


class TrainedKerasImageInferenceTests(unittest.TestCase):
    class Model:
        def __call__(self, tensor, training=False):
            self.tensor_shape = tensor.shape
            return [[.15, .85]]

    def test_saved_keras_adapter_uses_saved_mapping_and_dimensions(self):
        metadata = {"class_names": ["Building", "Grass"], "image_size": [64, 80], "architecture": "custom_cnn"}
        upload = FileStorage(stream=io.BytesIO(png_bytes("green")), filename="scene.png")
        model = self.Model()
        result = image_testing.run_trained_keras_image_test(model, metadata, upload)
        self.assertEqual(result["predicted_class"], "Grass")
        self.assertEqual(result["diagnostics"]["class_mapping"][1]["label"], "Grass")
        self.assertEqual(list(model.tensor_shape), [1, 64, 80, 3])
        self.assertIsNone(result["truth_match"])

    def test_image_training_workspace_route_renders(self):
        response = app.test_client().get("/image-training")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Start real training", response.data)
        self.assertIn(b"View training code", response.data)


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is required for real worker integration.")
class RealImageTrainingWorkerTests(unittest.TestCase):
    def test_background_training_logs_saves_reloadable_model_and_predicts(self):
        import tensorflow as tf

        dataset_id = "abcdeffedcba"
        with tempfile.TemporaryDirectory() as temporary, patch.multiple(
            image_training,
            IMAGE_DATASET_DIR=Path(temporary) / "datasets",
            IMAGE_JOB_DIR=Path(temporary) / "reports",
            IMAGE_MODEL_DIR=Path(temporary) / "models",
        ), patch.dict(os.environ, {"TF_NUM_INTEROP_THREADS": "1", "TF_NUM_INTRAOP_THREADS": "1"}):
            data_root = image_training.IMAGE_DATASET_DIR / dataset_id
            for split, count in (("train", 2), ("validation", 2), ("test", 1)):
                for class_name, color in (("Building", "gray"), ("Grass", "green")):
                    folder = data_root / split / class_name
                    folder.mkdir(parents=True)
                    for index in range(count):
                        (folder / f"{index}.png").write_bytes(png_bytes(color))
            profile = {"dataset_id": dataset_id, "class_names": ["Building", "Grass"],
                       "class_mapping": {"Building": 0, "Grass": 1},
                       "totals": {"train": 4, "validation": 4, "test": 2}}
            (data_root / "dataset.json").write_text(json.dumps(profile), encoding="utf-8")
            config = {"architecture": "custom_cnn", "training_mode": "scratch", "epochs": "1",
                      "batch_size": "2", "image_size": "64", "learning_rate": ".001",
                      "fine_tune_layers": "0", "augmentation": "", "early_stopping": "",
                      "save_checkpoint": "on"}
            job = image_training.create_training_job(dataset_id, config)
            deadline = time.monotonic() + 120
            status = image_training.get_training_job(job["job_id"])
            while status["status"] in {"queued", "running"} and time.monotonic() < deadline:
                time.sleep(.5)
                status = image_training.get_training_job(job["job_id"])
            process = image_training._PROCESSES.get(job["job_id"])
            if process:
                process.wait(timeout=10)
            self.assertEqual(status["status"], "completed", status.get("error"))
            self.assertEqual(status["history"][-1]["epoch"], 1)
            model_path = image_training.IMAGE_MODEL_DIR / job["job_id"] / "model.keras"
            model = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
            upload = FileStorage(stream=io.BytesIO(png_bytes("green")), filename="scene.png")
            result = image_testing.run_trained_keras_image_test(model, status["metadata"], upload)
            self.assertIn(result["predicted_class"], ["Building", "Grass"])
            self.assertEqual(status["metrics"]["evaluation_scope"], "test")
            self.assertIn("test_accuracy", status["metrics"])
            client = app.test_client()
            response = client.post("/image-test", data={
                "trained_image_model_id": job["job_id"],
                "image_file": (io.BytesIO(png_bytes("green")), "scene.png"),
                "true_label": "Grass",
            }, content_type="multipart/form-data")
            self.assertEqual(response.status_code, 200)
            self.assertIn(b"INFERENCE COMPLETE", response.data)
            self.assertIn(b"ModelGuard training class mapping", response.data)
            long_config = dict(config, epochs="100")
            cancellable = image_training.create_training_job(dataset_id, long_config)
            cancelled = image_training.cancel_training_job(cancellable["job_id"])
            process = image_training._PROCESSES.get(cancellable["job_id"])
            if process:
                process.wait(timeout=15)
            self.assertEqual(cancelled["status"], "cancelled")
            self.assertEqual(image_training.get_training_job(cancellable["job_id"])["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
