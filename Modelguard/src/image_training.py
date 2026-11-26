"""Image-folder dataset preparation and background Keras job helpers."""

from datetime import datetime
from io import BytesIO
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import threading
import uuid
import zipfile

from PIL import Image, ImageFile

try:
    from .dataset_io import (MAX_UPLOAD_BYTES, MAX_ARCHIVE_FILES, MAX_MEMBER_BYTES,
                             MAX_TOTAL_UNCOMPRESSED_BYTES, MAX_COMPRESSION_RATIO,
                             IMAGE_EXTENSIONS)
except ImportError:
    from dataset_io import (MAX_UPLOAD_BYTES, MAX_ARCHIVE_FILES, MAX_MEMBER_BYTES,
                            MAX_TOTAL_UNCOMPRESSED_BYTES, MAX_COMPRESSION_RATIO,
                            IMAGE_EXTENSIONS)


ROOT = Path(__file__).resolve().parents[1]
IMAGE_DATASET_DIR = ROOT / "datasets" / "image_training"
IMAGE_JOB_DIR = ROOT / "reports" / "image_training"
IMAGE_MODEL_DIR = ROOT / "models" / "image_training"
WORKER_PATH = Path(__file__).with_name("image_training_worker.py")
MAX_IMAGE_PIXELS = 10_000_000_000  # effectively unlimited
SPLITS = {"train", "validation", "val", "test"}
_JOB_LOCK = threading.Lock()
_PROCESSES = {}


def _upload_bytes(upload):
    if upload is None or not getattr(upload, "filename", ""):
        raise ValueError("Choose an image dataset ZIP file.")
    filename = upload.filename.replace("\\", "/").rsplit("/", 1)[-1]
    if Path(filename).suffix.lower() != ".zip":
        raise ValueError("Image classification training requires a .zip archive.")
    raw = upload.stream.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise ValueError("The uploaded ZIP file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Image dataset ZIP exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.")
    return filename, raw


def _validated_archive(raw):
    try:
        archive = zipfile.ZipFile(BytesIO(raw))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError("The uploaded file is not a valid ZIP archive.") from exc
    entries = archive.infolist()
    files = [entry for entry in entries if not entry.is_dir()]
    if not files:
        archive.close()
        raise ValueError("The ZIP archive contains no files.")
    if len(files) > MAX_ARCHIVE_FILES:
        archive.close()
        raise ValueError(f"Image ZIP is limited to {MAX_ARCHIVE_FILES} files.")
    total_size = 0
    for entry in entries:
        name = entry.filename
        parts = PurePosixPath(name).parts
        mode = entry.external_attr >> 16
        if ("\\" in name or "\x00" in name or PurePosixPath(name).is_absolute()
                or any(part in {".", ".."} for part in parts)
                or (parts and ":" in parts[0]) or stat.S_ISLNK(mode)):
            archive.close()
            raise ValueError("ZIP archive contains an unsafe path or symbolic link.")
        if entry.flag_bits & 1:
            archive.close()
            raise ValueError("Encrypted ZIP archives are not supported.")
        if entry.is_dir():
            continue
        if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
            archive.close()
            raise ValueError(f"Unsupported file in ZIP: {name}. Include JPG, JPEG, or PNG images only.")
        if entry.file_size > MAX_MEMBER_BYTES:
            archive.close()
            raise ValueError(f"Image '{name}' exceeds the {MAX_MEMBER_BYTES // (1024 * 1024)} MB per-file limit.")
        total_size += entry.file_size
        if total_size > MAX_TOTAL_UNCOMPRESSED_BYTES:
            archive.close()
            raise ValueError("ZIP archive expands beyond the 100 MB total limit.")
        if entry.file_size / max(entry.compress_size, 1) > MAX_COMPRESSION_RATIO:
            archive.close()
            raise ValueError(f"Image '{name}' has a suspicious compression ratio and was rejected.")
    return archive, files


def _dataset_entries(files):
    parsed = [(entry, PurePosixPath(entry.filename).parts) for entry in files]
    # Discard one common wrapper folder, often named dataset/ or my_dataset/.
    if (parsed and all(len(parts) >= 3 for _, parts in parsed)
            and len({parts[0] for _, parts in parsed}) == 1
            and next(iter({parts[0].lower() for _, parts in parsed})) not in SPLITS):
        parsed = [(entry, parts[1:]) for entry, parts in parsed]
    # Also accept dataset/train/<class>/image.jpg as a single wrapper.
    split_roots = {parts[0].lower() for _, parts in parsed if len(parts) >= 3}
    if split_roots and split_roots.issubset(SPLITS):
        if any(len(parts) < 3 for _, parts in parsed):
            raise ValueError("Every image must be inside a split and class folder, for example train/Building/image.jpg.")
        return [(entry, parts, parts[0].lower()) for entry, parts in parsed]
    if any(parts[0].lower() in SPLITS for _, parts in parsed):
        raise ValueError("Split folders must use the structure train/Class/image.jpg, validation/Class/image.jpg, and optionally test/Class/image.jpg.")
    if any(len(parts) < 2 for _, parts in parsed):
        raise ValueError("Every image must be inside a class folder, for example Building/image.jpg.")
    return [(entry, parts, "") for entry, parts in parsed]


def _validate_explicit_class_directories(archive, files):
    paths = [PurePosixPath(entry.filename).parts for entry in files]
    wrapper = None
    if (paths and all(len(parts) >= 3 for parts in paths)
            and len({parts[0] for parts in paths}) == 1
            and paths[0][0].lower() not in SPLITS):
        wrapper = paths[0][0]
    normalized_files = [parts[1:] if wrapper else parts for parts in paths]
    split_layout = any(parts and parts[0].lower() in SPLITS for parts in normalized_files)
    empty = []
    for entry in archive.infolist():
        if not entry.is_dir():
            continue
        parts = PurePosixPath(entry.filename).parts
        if wrapper and parts and parts[0] == wrapper:
            parts = parts[1:]
        if split_layout and len(parts) == 2 and parts[0].lower() in SPLITS:
            prefix = parts
        elif not split_layout and len(parts) == 1:
            prefix = parts
        else:
            continue
        if not any(len(path) > len(prefix) and path[:len(prefix)] == prefix for path in normalized_files):
            empty.append("/".join(prefix))
    if empty:
        raise ValueError("Empty class folders were found: " + ", ".join(empty[:8]))


def _verify_image(archive, entry):
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        with archive.open(entry) as stream:
            with Image.open(stream) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise ValueError("Only JPG, JPEG, and PNG image contents are supported.")
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image exceeds the 20 megapixel limit.")
                image.verify()
    except Exception as exc:
        raise ValueError(f"Could not decode image '{entry.filename}': {str(exc).splitlines()[0][:200]}") from exc


def _allocate_classwise(class_files, validation_fraction, test_fraction, seed):
    import random
    rng = random.Random(seed)
    assigned = {"train": [], "validation": [], "test": []}
    for class_name, entries in sorted(class_files.items()):
        shuffled = list(entries)
        rng.shuffle(shuffled)
        count = len(shuffled)
        val_count = int(round(count * validation_fraction))
        test_count = int(round(count * test_fraction))
        if validation_fraction and val_count == 0:
            val_count = 1
        if test_fraction and test_count == 0:
            test_count = 1
        while count - val_count - test_count < 1:
            if test_count and (test_count >= val_count or not val_count):
                test_count -= 1
            elif val_count:
                val_count -= 1
            else:
                break
        if validation_fraction and not val_count:
            raise ValueError(f"Class '{class_name}' needs more images to create the requested validation split.")
        if test_fraction and not test_count:
            raise ValueError(f"Class '{class_name}' needs more images to create the requested test split.")
        if count - val_count - test_count < 1:
            raise ValueError(f"Class '{class_name}' needs more images to leave at least one training image.")
        assigned["train"].extend((class_name, entry) for entry in shuffled[:count - val_count - test_count])
        assigned["validation"].extend((class_name, entry) for entry in shuffled[count - val_count - test_count:count - test_count])
        if test_count:
            assigned["test"].extend((class_name, entry) for entry in shuffled[count - test_count:])
    return assigned


def prepare_image_dataset(upload, validation_fraction=.1, test_fraction=.1, seed=42):
    """Validate and safely materialize an archive into isolated split/class folders."""
    filename, raw = _upload_bytes(upload)
    if (not math.isfinite(validation_fraction) or not math.isfinite(test_fraction)
            or not 0 <= validation_fraction < 1 or not 0 <= test_fraction < 1
            or validation_fraction + test_fraction >= 1):
        raise ValueError("Validation and test split percentages must leave at least 1% of images for training.")
    archive, files = _validated_archive(raw)
    dataset_id = uuid.uuid4().hex[:12]
    target_dir = IMAGE_DATASET_DIR / dataset_id
    try:
        _validate_explicit_class_directories(archive, files)
        entries = _dataset_entries(files)
        if not entries:
            raise ValueError("No class-organized images were found. Use Class/image.jpg or train/Class/image.jpg folders.")
        split_mode = any(split for _, _, split in entries)
        if split_mode:
            class_names = sorted({parts[1] for _, parts, split in entries if split == "train"})
            if len(class_names) < 2:
                raise ValueError("The training split must contain at least two class folders with images.")
            by_split = {split: [] for split in ("train", "validation", "test")}
            for entry, parts, split in entries:
                if len(parts) < 3:
                    continue
                split = "validation" if split == "val" else split
                by_split[split].append((parts[1], entry))
            train_classes = {name for name, _ in by_split["train"]}
            if set(class_names) != train_classes:
                raise ValueError("Training class folders are inconsistent.")
            for split in ("validation", "test"):
                split_classes = {name for name, _ in by_split[split]}
                if split_classes and split_classes != set(class_names):
                    missing = sorted(set(class_names) - split_classes)
                    extra = sorted(split_classes - set(class_names))
                    raise ValueError(f"{split.title()} folders must match training classes. Missing: {missing}; extra: {extra}.")
            if not by_split["validation"]:
                # Only use images from the supplied training folders to create validation data.
                grouped = {name: [] for name in class_names}
                for name, entry in by_split["train"]:
                    grouped[name].append(entry)
                generated = _allocate_classwise(grouped, validation_fraction or .1, 0, seed)
                by_split["train"] = generated["train"]
                by_split["validation"] = generated["validation"]
            assignment = [(split, name, entry) for split, items in by_split.items() for name, entry in items]
            source_label = "Provided train/validation/test folders" if any(by_split["test"]) else "Provided train/validation folders"
        else:
            grouped = {}
            for entry, parts, _split in entries:
                if len(parts) < 2:
                    raise ValueError(f"Image '{entry.filename}' is not inside a class folder.")
                grouped.setdefault(parts[0], []).append(entry)
            class_names = sorted(grouped)
            if len(class_names) < 2:
                raise ValueError("Dataset needs at least two class folders containing images.")
            allocated = _allocate_classwise(grouped, validation_fraction, test_fraction, seed)
            assignment = [(split, name, entry) for split, items in allocated.items() for name, entry in items]
            source_label = "Configured per-class random split"

        counts = {split: {name: 0 for name in class_names} for split in ("train", "validation", "test")}
        # Verify every image before writing any archive member to disk.
        for _split, _name, entry in assignment:
            _verify_image(archive, entry)
        target_dir.mkdir(parents=True, exist_ok=False)
        for split, class_name, entry in assignment:
            destination = target_dir / split / class_name / f"{uuid.uuid4().hex}_{PurePosixPath(entry.filename).name}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, destination.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            counts[split][class_name] += 1
        for class_name in class_names:
            if counts["train"][class_name] == 0:
                raise ValueError(f"Class '{class_name}' has no training images after splitting.")
        if not any(counts["validation"].values()):
            raise ValueError("Dataset has no validation images; increase the validation split.")
        profile = {"dataset_id": dataset_id, "filename": filename, "class_names": class_names,
                   "class_mapping": {name: i for i, name in enumerate(class_names)},
                   "counts": counts, "totals": {split: sum(values.values()) for split, values in counts.items()},
                   "split_source": source_label, "image_size_limit": MAX_IMAGE_PIXELS}
        (target_dir / "dataset.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
        return profile
    except Exception:
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        raise
    finally:
        archive.close()


def validate_training_config(data, dataset_profile):
    allowed_arch = {"custom_cnn", "mobilenet_v2"}
    arch = str(data.get("architecture", "custom_cnn"))
    mode = str(data.get("training_mode", "scratch"))
    if arch not in allowed_arch:
        raise ValueError("Choose Custom CNN or MobileNetV2 architecture.")
    if mode not in {"scratch", "transfer"}:
        raise ValueError("Choose training from scratch or transfer learning.")
    if mode == "transfer" and arch != "mobilenet_v2":
        raise ValueError("Transfer learning is available for MobileNetV2 only.")
    config = {"architecture": arch, "training_mode": mode,
              "epochs": _integer(data.get("epochs", 10), "Epochs", 1, 300),
              "batch_size": _integer(data.get("batch_size", 32), "Batch size", 1, 256),
              "image_size": _integer(data.get("image_size", 160), "Image size", 64, 512),
              "learning_rate": _number(data.get("learning_rate", .001), "Learning rate", .000001, 1),
              "fine_tune_layers": _integer(data.get("fine_tune_layers", 20), "Fine-tune layers", 0, 150),
              "pretrained_source": str(data.get("pretrained_source", "imagenet")),
              "local_weights_file": "", "augmentation": bool(data.get("augmentation")),
              "early_stopping": bool(data.get("early_stopping")),
              "save_checkpoint": bool(data.get("save_checkpoint", True)),
              "class_names": dataset_profile["class_names"], "class_mapping": dataset_profile["class_mapping"],
              "dataset_id": dataset_profile["dataset_id"], "seed": 42}
    if config["image_size"] % 2:
        raise ValueError("Image size must be an even number between 64 and 512.")
    if mode == "transfer":
        if config["pretrained_source"] not in {"imagenet", "local"}:
            raise ValueError("Choose ImageNet pretrained weights or a compatible local checkpoint.")
        if config["pretrained_source"] == "imagenet" and config["fine_tune_layers"] > 150:
            raise ValueError("MobileNetV2 supports up to 150 fine-tune layers.")
    return config


def _integer(value, label, minimum, maximum):
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a whole number from {minimum} to {maximum}.") from exc
    if not minimum <= number <= maximum:
        raise ValueError(f"{label} must be between {minimum} and {maximum}.")
    return number


def _number(value, label, minimum, maximum):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number from {minimum} to {maximum}.") from exc
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise ValueError(f"{label} must be between {minimum} and {maximum}.")
    return number


def create_training_job(dataset_id, config, local_weights=None):
    if not (len(dataset_id) == 12 and all(c in "0123456789abcdef" for c in dataset_id)):
        raise ValueError("Select a valid inspected image dataset.")
    dataset_dir = IMAGE_DATASET_DIR / dataset_id
    manifest_path = dataset_dir / "dataset.json"
    if not manifest_path.is_file():
        raise ValueError("The inspected image dataset is no longer available. Upload it again.")
    profile = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = validate_training_config(config, profile)
    if config["training_mode"] == "transfer" and config["pretrained_source"] == "local":
        if local_weights is None or not getattr(local_weights, "filename", ""):
            raise ValueError("Choose a compatible MobileNetV2 feature-extractor checkpoint file.")
        filename = Path(local_weights.filename.replace("\\", "/")).name
        if not filename.lower().endswith(".weights.h5"):
            raise ValueError("For safety, local pretrained checkpoints must use the Keras .weights.h5 format.")
        raw = local_weights.stream.read(512 * 1024 * 1024 + 1)
        if not raw or len(raw) > 512 * 1024 * 1024:
            raise ValueError("Checkpoint must be non-empty and no larger than 512 MB.")
        local_path = IMAGE_DATASET_DIR / dataset_id / "pretrained_checkpoint" / filename
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(raw)
        config["local_weights_file"] = str(local_path)
    with _JOB_LOCK:
        active = [job_id for job_id in _PROCESSES if _job_status(job_id).get("status") in {"queued", "running"}]
        if active:
            raise ValueError("An image training job is already running. Wait for it to finish or cancel it first.")
        job_id = uuid.uuid4().hex[:12]
        job_dir = IMAGE_JOB_DIR / job_id
        model_dir = IMAGE_MODEL_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        model_dir.mkdir(parents=True, exist_ok=False)
        config.update({"job_id": job_id, "dataset_dir": str(dataset_dir), "job_dir": str(job_dir),
                       "model_dir": str(model_dir), "created_at": datetime.now().isoformat(timespec="seconds")})
        config_path = job_dir / "config.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        _write_status(job_dir / "status.json", {"job_id": job_id, "status": "queued", "epoch": 0,
            "total_epochs": config["epochs"], "history": [], "created_at": config["created_at"]})
        command = [sys.executable, str(WORKER_PATH), str(config_path)]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        log = (job_dir / "worker.log").open("wb")
        try:
            process = subprocess.Popen(command, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT)
        except Exception:
            log.close()
            _write_status(job_dir / "status.json", {"job_id": job_id, "status": "failed",
                "error": "Could not start the image training worker process."})
            raise
        log.close()
        _PROCESSES[job_id] = process
        return {"job_id": job_id, "status": "queued"}


def _write_status(path, status):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _job_status(job_id):
    path = IMAGE_JOB_DIR / job_id / "status.json"
    if not path.is_file():
        return {"job_id": job_id, "status": "unknown", "error": "Training job not found."}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"job_id": job_id, "status": "failed", "error": "Training status file could not be read."}


def get_training_job(job_id):
    if len(job_id) != 12 or any(c not in "0123456789abcdef" for c in job_id):
        return {"job_id": job_id, "status": "unknown", "error": "Training job not found."}
    status = _job_status(job_id)
    process = _PROCESSES.get(job_id)
    if status.get("status") in {"queued", "running"} and process and process.poll() is not None:
        status.update({"status": "failed", "phase": "failed",
                       "error": f"Training worker exited unexpectedly with code {process.returncode} before saving results."})
        _write_status(IMAGE_JOB_DIR / job_id / "status.json", status)
    return status


def cancel_training_job(job_id):
    if len(job_id) != 12 or any(c not in "0123456789abcdef" for c in job_id):
        return {"job_id": job_id, "status": "unknown", "error": "Training job not found."}
    with _JOB_LOCK:
        status = _job_status(job_id)
        if status.get("status") not in {"queued", "running"}:
            return status
        process = _PROCESSES.get(job_id)
        if process and process.poll() is None:
            process.terminate()
        status.update({"status": "cancelled", "error": "Training was cancelled by the user."})
        _write_status(IMAGE_JOB_DIR / job_id / "status.json", status)
        return status


def list_trained_image_models():
    models = []
    if not IMAGE_MODEL_DIR.is_dir():
        return models
    for model_dir in sorted(IMAGE_MODEL_DIR.iterdir(), key=lambda path: path.stat().st_mtime, reverse=True):
        manifest = model_dir / "metadata.json"
        model_path = model_dir / "model.keras"
        if model_dir.is_dir() and manifest.is_file() and model_path.is_file():
            try:
                item = json.loads(manifest.read_text(encoding="utf-8"))
                item["model_id"] = model_dir.name
                models.append(item)
            except (OSError, ValueError):
                continue
    return models

