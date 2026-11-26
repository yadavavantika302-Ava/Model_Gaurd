"""Background Keras image-classification worker; this file is the executed training code."""

import json
import os
from pathlib import Path
import sys
import time
import traceback


def _save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def run(config_path):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    job_dir = Path(config["job_dir"])
    model_dir = Path(config["model_dir"])
    status_path = job_dir / "status.json"
    start = time.perf_counter()
    status = {"job_id": config["job_id"], "status": "running", "epoch": 0,
              "total_epochs": config["epochs"], "history": [], "created_at": config["created_at"],
              "started_at": time.time()}
    _save_json(status_path, status)

    try:
        import numpy as np
        import tensorflow as tf
        from sklearn.metrics import classification_report, confusion_matrix

        tf.keras.utils.set_random_seed(config["seed"])
        # GPU usage is reported from TensorFlow's actual device discovery.
        gpus = tf.config.list_physical_devices("GPU")
        status["hardware"] = {"tensorflow_version": tf.__version__, "gpu_detected": bool(gpus),
                              "gpu_devices": [device.name for device in gpus],
                              "execution_device": "GPU detected; actual use unverified" if gpus else "CPU (no GPU detected)"}
        image_size = config["image_size"]
        batch_size = config["batch_size"]
        class_names = config["class_names"]
        data_dir = Path(config["dataset_dir"])

        def load_split(name, shuffle):
            folder = data_dir / name
            if not folder.is_dir() or not any(folder.iterdir()):
                return None
            dataset = tf.keras.utils.image_dataset_from_directory(
                folder, labels="inferred", label_mode="int", class_names=class_names,
                image_size=(image_size, image_size), batch_size=batch_size, shuffle=shuffle,
                seed=config["seed"], interpolation="bilinear")
            options = tf.data.Options()
            options.threading.private_threadpool_size = 4
            options.threading.max_intra_op_parallelism = 1
            return dataset.with_options(options).prefetch(1)

        train_ds = load_split("train", True)
        validation_ds = load_split("validation", False)
        test_ds = load_split("test", False)
        if train_ds is None or validation_ds is None:
            raise ValueError("Training and validation image folders must both contain readable class images.")

        augmentation = tf.keras.Sequential(name="data_augmentation")
        if config["augmentation"]:
            augmentation.add(tf.keras.layers.RandomFlip("horizontal"))
            augmentation.add(tf.keras.layers.RandomRotation(.08))
            augmentation.add(tf.keras.layers.RandomZoom(.1))

        inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="image_rgb_0_255")
        x = augmentation(inputs) if config["augmentation"] else inputs
        if config["architecture"] == "mobilenet_v2":
            weights = "imagenet" if config["training_mode"] == "transfer" and config["pretrained_source"] == "imagenet" else None
            base = tf.keras.applications.MobileNetV2(include_top=False, weights=weights,
                input_shape=(image_size, image_size, 3))
            if config["training_mode"] == "transfer":
                if config["pretrained_source"] == "local":
                    checkpoint = Path(config.get("local_weights_file", ""))
                    if not checkpoint.is_file():
                        raise ValueError("The selected local MobileNetV2 checkpoint is unavailable.")
                    try:
                        base.load_weights(checkpoint)
                    except Exception as exc:
                        raise ValueError("The local checkpoint is not compatible with MobileNetV2 include_top=False weights: " + str(exc).splitlines()[0][:200]) from exc
                base.trainable = False
                fine_tune = config["fine_tune_layers"]
                if fine_tune:
                    base.trainable = True
                    for layer in base.layers[:-fine_tune]:
                        layer.trainable = False
            else:
                base.trainable = True
            x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1, name="mobilenet_v2_preprocess")(x)
            x = base(x, training=(config["training_mode"] == "scratch"))
            x = tf.keras.layers.GlobalAveragePooling2D()(x)
            x = tf.keras.layers.Dropout(.2)(x)
        else:
            x = tf.keras.layers.Rescaling(1 / 255.0, name="rescale_0_1")(x)
            for filters in (32, 64, 128):
                x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
                x = tf.keras.layers.BatchNormalization()(x)
                x = tf.keras.layers.Activation("relu")(x)
                x = tf.keras.layers.MaxPooling2D()(x)
            x = tf.keras.layers.GlobalAveragePooling2D()(x)
            x = tf.keras.layers.Dropout(.25)(x)
        outputs = tf.keras.layers.Dense(len(class_names), activation="softmax", name="class_probabilities")(x)
        model = tf.keras.Model(inputs, outputs, name=f"modelguard_{config['architecture']}")
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=config["learning_rate"]),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])

        callbacks = []
        checkpoint_path = model_dir / "best_checkpoint.keras"
        if config["save_checkpoint"]:
            callbacks.append(tf.keras.callbacks.ModelCheckpoint(str(checkpoint_path), monitor="val_loss",
                save_best_only=True, save_weights_only=False, mode="min", verbose=0))
        if config["early_stopping"]:
            callbacks.append(tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                restore_best_weights=True, verbose=0))

        class ProgressCallback(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = {key: float(value) for key, value in (logs or {}).items() if value is not None}
                row = {"epoch": epoch + 1, **logs, "elapsed_seconds": round(time.perf_counter() - start, 2)}
                status["epoch"] = epoch + 1
                status["current_metrics"] = row
                status["history"].append(row)
                _save_json(job_dir / "history.json", status["history"])
                _save_json(status_path, status)

        callbacks.append(ProgressCallback())
        status["phase"] = "loading_and_building"
        _save_json(status_path, status)
        try:
            history = model.fit(train_ds, validation_data=validation_ds, epochs=config["epochs"], callbacks=callbacks, verbose=0)
        except Exception as exc:
            if config["training_mode"] == "transfer" and config["pretrained_source"] == "imagenet":
                message = str(exc).splitlines()[0][:250]
                raise ValueError("MobileNetV2 ImageNet weights could not be loaded or training failed. Check internet access or use a compatible local .weights.h5 checkpoint. " + message) from exc
            raise

        best_model_path = checkpoint_path if checkpoint_path.is_file() else None
        if best_model_path:
            final_model = tf.keras.models.load_model(best_model_path, compile=False, safe_mode=True)
            final_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=config["learning_rate"]),
                                loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        else:
            final_model = model
        model_path = model_dir / "model.keras"
        final_model.save(model_path)

        evaluation_ds = test_ds if test_ds is not None else validation_ds
        evaluation_scope = "test" if test_ds is not None else "validation"
        evaluation = final_model.evaluate(evaluation_ds, verbose=0, return_dict=True)
        y_true = np.concatenate([labels.numpy() for _, labels in evaluation_ds], axis=0)
        probabilities = final_model.predict(evaluation_ds, verbose=0)
        y_pred = np.argmax(probabilities, axis=1)
        matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
        report = classification_report(y_true, y_pred, labels=list(range(len(class_names))),
            target_names=class_names, output_dict=True, zero_division=0)
        history_data = history.history
        metrics = {"final_train_loss": float(history_data["loss"][-1]),
                   "final_validation_loss": float(history_data["val_loss"][-1]),
                   "final_train_accuracy": float(history_data["accuracy"][-1]),
                   "final_validation_accuracy": float(history_data["val_accuracy"][-1]),
                   "evaluation_scope": evaluation_scope,
                   "evaluation_accuracy": float(evaluation.get("accuracy", 0.0)),
                   "confusion_matrix": matrix.tolist(), "class_names": class_names,
                   "classification_report": report,
                   "training_duration_seconds": round(time.perf_counter() - start, 2)}
        if test_ds is not None:
            metrics["test_accuracy"] = float(evaluation.get("accuracy", 0.0))
        saved_history = [{"epoch": index + 1, **{key: float(values[index]) for key, values in history_data.items()}}
                         for index in range(len(history_data.get("loss", [])))]
        _save_json(job_dir / "history.json", saved_history)
        metadata = {"job_id": config["job_id"], "created_at": config["created_at"],
                    "architecture": config["architecture"], "training_mode": config["training_mode"],
                    "class_names": class_names, "class_mapping": config["class_mapping"],
                    "image_size": [image_size, image_size], "preprocessing": "RGB resize; normalization is embedded in the Keras model",
                    "input_range": "0..255 RGB", "training_config": {key: value for key, value in config.items()
                        if key not in {"dataset_dir", "job_dir", "model_dir", "local_weights_file"}},
                    "history": saved_history,
                    "metrics": metrics, "dataset_counts": json.loads((data_dir / "dataset.json").read_text(encoding="utf-8"))["totals"],
                    "hardware": status.get("hardware"), "model_file": "model.keras"}
        _save_json(model_dir / "metadata.json", metadata)
        status.update({"status": "completed", "phase": "completed", "epoch": len(saved_history),
            "history": saved_history, "metrics": metrics, "metadata": metadata,
            "model_id": config["job_id"], "model_url": f"/image-training/models/{config['job_id']}/download",
            "code_url": f"/image-training/jobs/{config['job_id']}/code",
            "config_url": f"/image-training/jobs/{config['job_id']}/config",
            "completed_at": time.time(), "elapsed_seconds": round(time.perf_counter() - start, 2)})
        _save_json(job_dir / "status.json", status)
    except Exception as exc:
        message = str(exc).splitlines()[0][:500]
        if "No module named 'tensorflow'" in message or "No module named tensorflow" in message:
            message = "TensorFlow is not installed in the Python environment running ModelGuard. Install the image-training requirements in a supported Python environment, then restart the app."
        elif config.get("training_mode") == "transfer" and config.get("pretrained_source") == "imagenet" and "MobileNetV2" in config.get("architecture", ""):
            message = "MobileNetV2 ImageNet initialization failed. Check internet access or use a compatible local .weights.h5 checkpoint. " + message
        status.update({"status": "failed", "phase": "failed", "error": message,
            "traceback": traceback.format_exc()[-4000:], "elapsed_seconds": round(time.perf_counter() - start, 2)})
        _save_json(status_path, status)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python image_training_worker.py <config.json>")
    run(sys.argv[1])

