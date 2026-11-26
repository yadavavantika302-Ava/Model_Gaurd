"""Bounded readers and archive inspection for supported ModelGuard datasets.

ZIP contents are validated and read from memory; nothing is extracted or executed.
"""

from io import BytesIO
from pathlib import PurePosixPath
import stat
import zipfile

import pandas as pd
from PIL import Image, ImageFile


MAX_UPLOAD_BYTES = 10 * 1024 * 1024 * 1024   # 10 GB — no practical limit
MAX_ARCHIVE_FILES = 1_000_000               # effectively unlimited
MAX_MEMBER_BYTES = 10 * 1024 * 1024 * 1024  # 10 GB — no practical limit
MAX_TOTAL_UNCOMPRESSED_BYTES = 10 * 1024 * 1024 * 1024  # 10 GB — no practical limit
MAX_COMPRESSION_RATIO = 10_000              # effectively unlimited
MAX_IMAGE_PIXELS = 10_000_000_000          # effectively unlimited
TABULAR_EXTENSIONS = {".csv", ".xlsx", ".parquet"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _read_upload(upload, label):
    if not upload or not getattr(upload, "filename", ""):
        raise ValueError(f"{label} is required.")
    filename = upload.filename
    raw = upload.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"{label} exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.")
    return filename, raw


def _read_table_bytes(raw, filename, nrows=100000):
    suffix = PurePosixPath(filename).suffix.lower()
    stream = BytesIO(raw)
    if suffix == ".csv":
        try:
            return pd.read_csv(stream, nrows=nrows)
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            raise ValueError(f"Could not read {filename} as a valid CSV: {exc}") from exc
    if suffix == ".xlsx":
        try:
            return pd.read_excel(stream, nrows=nrows, engine="openpyxl")
        except ImportError as exc:
            raise ValueError("XLSX reading requires openpyxl. Install it with `py -3.13 -m pip install openpyxl`.") from exc
        except Exception as exc:
            raise ValueError(f"Could not read {filename} as a valid XLSX workbook: {exc}") from exc
    if suffix == ".parquet":
        try:
            return pd.read_parquet(stream, engine="pyarrow")
        except ImportError as exc:
            raise ValueError("Parquet reading is optional. Install pyarrow with `py -3.13 -m pip install pyarrow`.") from exc
        except Exception as exc:
            raise ValueError(f"Could not read {filename} as valid Parquet data: {exc}") from exc
    raise ValueError(f"Unsupported tabular format for {filename}. Choose CSV, XLSX, Parquet, or a supported ZIP archive.")


def _validate_zip(raw, label):
    try:
        archive = zipfile.ZipFile(BytesIO(raw))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError(f"{label} is not a valid ZIP archive.") from exc
    entries = archive.infolist()
    files = [entry for entry in entries if not entry.is_dir()]
    if not files:
        archive.close()
        raise ValueError(f"{label} ZIP archive contains no files.")
    if len(files) > MAX_ARCHIVE_FILES:
        archive.close()
        raise ValueError(f"ZIP archive is limited to {MAX_ARCHIVE_FILES} files.")
    total_size = 0
    for entry in entries:
        name = entry.filename
        posix = PurePosixPath(name)
        mode = entry.external_attr >> 16
        if ("\\" in name or "\x00" in name or posix.is_absolute()
                or any(part in {"..", "."} for part in posix.parts)
                or (posix.parts and ":" in posix.parts[0])
                or stat.S_ISLNK(mode)):
            archive.close()
            raise ValueError("ZIP archive contains an unsafe path or link; no files were extracted.")
        if entry.flag_bits & 0x1:
            archive.close()
            raise ValueError("Encrypted ZIP archives are not supported.")
        if entry.is_dir():
            continue
        if entry.file_size > MAX_MEMBER_BYTES:
            archive.close()
            raise ValueError(f"ZIP member '{name}' exceeds the {MAX_MEMBER_BYTES // (1024 * 1024)} MB per-file limit.")
        total_size += entry.file_size
        if total_size > MAX_TOTAL_UNCOMPRESSED_BYTES:
            archive.close()
            raise ValueError("ZIP archive expands beyond the 100 MB total limit.")
        ratio = entry.file_size / max(entry.compress_size, 1)
        if ratio > MAX_COMPRESSION_RATIO:
            archive.close()
            raise ValueError(f"ZIP member '{name}' has a suspicious compression ratio and was rejected.")
    return archive, files


def _safe_extension(filename):
    return PurePosixPath(filename).suffix.lower()


def read_tabular_upload(upload, label="Dataset", nrows=100000):
    filename, raw = _read_upload(upload, label)
    suffix = _safe_extension(filename)
    if suffix != ".zip":
        frame = _read_table_bytes(raw, filename, nrows=nrows)
    else:
        archive, files = _validate_zip(raw, label)
        try:
            if any(_safe_extension(entry.filename) not in TABULAR_EXTENSIONS for entry in files):
                raise ValueError("Tabular ZIP archives may contain only CSV, XLSX, or Parquet files.")
            if len(files) != 1:
                raise ValueError("Tabular ZIP archives must contain exactly one supported dataset file.")
            entry = files[0]
            member_bytes = archive.read(entry)
            frame = _read_table_bytes(member_bytes, entry.filename, nrows=nrows)
        finally:
            archive.close()
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("The uploaded dataset has no rows or columns.")
    if len(frame) > nrows:
        frame = frame.iloc[:nrows].copy()
    return frame


def inspect_image_zip(upload):
    filename, raw = _read_upload(upload, "Image dataset ZIP")
    if _safe_extension(filename) != ".zip":
        raise ValueError("Image folder datasets must be uploaded as a ZIP archive.")
    archive, files = _validate_zip(raw, "Image dataset")
    try:
        unsupported = [entry.filename for entry in files if _safe_extension(entry.filename) not in IMAGE_EXTENSIONS]
        if unsupported:
            raise ValueError("Image ZIP may contain only JPG, JPEG, and PNG files. Unsupported files: " + ", ".join(unsupported[:5]))
        image_entries = [entry for entry in files if _safe_extension(entry.filename) in IMAGE_EXTENSIONS]
        # Support either class/image.jpg or one top-level wrapper around class/image.jpg.
        paths = [(entry, PurePosixPath(entry.filename).parts) for entry in image_entries]
        common_root = None
        if paths and all(len(parts) >= 3 for _entry, parts in paths):
            roots = {parts[0] for _entry, parts in paths}
            if len(roots) == 1:
                common_root = next(iter(roots))
        class_counts = {}
        for entry, parts in paths:
            relative = parts[1:] if common_root else parts
            if len(relative) < 2 or not relative[0]:
                raise ValueError("Image ZIP needs class-organized folders such as dataset/grass/image.jpg.")
            class_name = relative[0]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        if len(class_counts) < 2:
            raise ValueError("Image ZIP needs at least two class folders, each containing images.")
        # Verify one image payload and dimensions without decoding the complete collection.
        sample_bytes = archive.read(image_entries[0])
        Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        try:
            with Image.open(BytesIO(sample_bytes)) as image:
                image.verify()
        except Exception as exc:
            raise ValueError(f"Could not verify sample image '{image_entries[0].filename}': {exc}") from exc
        return {"filename": filename, "file_count": len(image_entries), "class_counts": dict(sorted(class_counts.items())),
                "sample_file": image_entries[0].filename, "mapping_source": "Class folder name",
                "preview_files": [entry.filename for entry in image_entries[:12]],
                "note": "Folder names are treated as candidate labels. Confirm their meaning and output order before model evaluation."}
    finally:
        archive.close()


def inspect_dataset_upload(upload, kind):
    """Validate a dataset upload and return a compact, safe preview summary."""
    if kind == "image":
        return {"kind": kind, "image_dataset": inspect_image_zip(upload)}
    if kind not in {"tabular", "text", "timeseries"}:
        raise ValueError("Choose tabular, image, text, or time-series data.")
    frame = read_tabular_upload(upload, f"{kind.title()} dataset")
    preview = frame.head(8).astype(object).where(pd.notna(frame.head(8)), None)
    return {"kind": kind, "rows": len(frame), "columns": len(frame.columns),
            "column_names": [str(column) for column in frame.columns],
            "missing_cells": int(frame.isna().sum().sum()),
            "preview": preview.to_dict(orient="records"),
            "supported_label_fields": kind in {"text", "tabular"},
            "note": "This validates and previews a tabular file. Training support depends on the selected workflow."}
