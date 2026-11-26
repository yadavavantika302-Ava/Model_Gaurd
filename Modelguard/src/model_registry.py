"""Metadata view for model artifacts produced by ModelGuard itself.

Uploaded pickle/joblib files are intentionally not discovered or loaded here.
"""

from importlib import metadata as package_metadata
from pathlib import Path
import re


RUN_ID_PATTERN = re.compile(r"[a-f0-9]{12}")


def _version(distribution):
    try:
        return package_metadata.version(distribution)
    except package_metadata.PackageNotFoundError:
        return "not installed"


def describe_training_run(run, model_dir):
    """Return honest, UI-ready metadata for a ModelGuard-generated run."""
    run_id = run.get("run_id", "")
    if not RUN_ID_PATTERN.fullmatch(run_id):
        return None

    artifact = Path(model_dir) / f"{run_id}.joblib"
    if not artifact.is_file():
        return None

    task = run.get("task", "unknown")
    algorithm = run.get("algorithm", "unknown")
    if task in {"classification", "regression"}:
        paradigm = "supervised learning"
        output = "Predicted class" if task == "classification" else "Numeric prediction"
        evaluation = ["Separate labelled CSV data", "Holdout metrics from the original training run"]
        if task == "classification":
            evaluation.append("Accuracy, weighted precision, recall, and F1 when labels are supplied")
        else:
            evaluation.append("MAE, RMSE, and R² when labels are supplied")
    elif task == "clustering":
        paradigm = "unsupervised learning"
        output = "Cluster assignment"
        evaluation = ["Cluster counts on compatible CSV rows", "Silhouette score when cluster and sample conditions permit"]
    else:
        paradigm = "unknown"
        output = "Not recorded"
        evaluation = []

    return {
        "run_id": run_id,
        "name": f"{algorithm.replace('_', ' ').title()} · {task.title()}",
        "format": "ModelGuard-generated joblib pipeline",
        "runtime": "scikit-learn",
        "runtime_version": _version("scikit-learn"),
        "paradigm": paradigm,
        "task": task,
        "algorithm": algorithm,
        "input_features": run.get("features") or [],
        "input_shape": f"Rows × {len(run.get('features') or [])} named tabular features",
        "output_schema": output,
        "class_labels": "Not recorded in the run metadata; confirm from training data/model if needed"
        if task == "classification" else "Not applicable",
        "preprocessing": "Saved pipeline: median imputation and scaling for numeric features; mode imputation and one-hot encoding for categorical features.",
        "supported_evaluation": evaluation,
        "supported_explanations": "Existing checker explanations where the pipeline exposes compatible methods; these are behavior descriptions, not causal claims.",
        "limitations": [
            "This registry only lists artifacts created by ModelGuard and does not deserialize user-uploaded pickle/joblib files.",
            "A registry entry confirms metadata and artifact presence; it is not a fresh performance or reliability assessment.",
            "Reinforcement learning, dimensionality reduction, and anomaly detection adapters are not implemented in this build.",
        ],
        "created_at": run.get("created_at", "Unknown"),
        "rows": run.get("rows"),
        "train_rows": run.get("train_rows"),
        "test_rows": run.get("test_rows"),
        "metrics": run.get("metrics", {}),
        "artifact_available": True,
    }


def build_model_registry(runs, model_dir):
    """List only validated internal training runs with present model artifacts."""
    entries = [describe_training_run(run, model_dir) for run in runs]
    return [entry for entry in entries if entry is not None]
