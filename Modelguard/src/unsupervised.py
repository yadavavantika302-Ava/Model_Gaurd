"""Task-specific, bounded unsupervised analyses for tabular data."""

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE, trustworthiness
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


MAX_ROWS = 10000
MAX_COLUMNS = 50
MAX_EMBEDDING_ROWS = 3000


def _prepare(data):
    if data.empty or len(data) < 5:
        raise ValueError("Upload at least 5 rows for unsupervised analysis.")
    if len(data) > MAX_ROWS:
        raise ValueError(f"Unsupervised analysis is limited to {MAX_ROWS:,} rows per run.")
    if len(data.columns) > MAX_COLUMNS:
        raise ValueError(f"Unsupervised analysis is limited to {MAX_COLUMNS} input columns.")
    frame = data.replace([np.inf, -np.inf], np.nan).copy()
    frame = frame.loc[:, frame.nunique(dropna=True) > 1]
    if frame.shape[1] == 0:
        raise ValueError("All dataset columns are empty or constant.")
    numeric = list(frame.select_dtypes(include=["number", "bool"]).columns)
    categorical = [column for column in frame.columns if column not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", max_categories=100)),
        ]), categorical))
    matrix = ColumnTransformer(transformers, remainder="drop").fit_transform(frame)
    matrix = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("Preprocessing produced non-finite values; inspect missing or invalid cells.")
    if matrix.shape[1] > 2000:
        raise ValueError("Preprocessed data exceeds 2,000 features. Reduce categorical levels first.")
    return frame, matrix


def _plot_points(coordinates, labels=None, maximum=600):
    points = np.asarray(coordinates, dtype=float)
    if len(points) > maximum:
        ids = np.linspace(0, len(points) - 1, maximum, dtype=int)
        points = points[ids]
        if labels is not None:
            labels = np.asarray(labels)[ids]
    x_min, x_max = float(points[:, 0].min()), float(points[:, 0].max())
    y_min, y_max = float(points[:, 1].min()), float(points[:, 1].max())
    x_span, y_span = max(x_max - x_min, 1e-9), max(y_max - y_min, 1e-9)
    result = []
    for index, (x, y) in enumerate(points):
        result.append({
            "x": round(20 + 560 * (x - x_min) / x_span, 2),
            "y": round(20 + 330 * (1 - (y - y_min) / y_span), 2),
            "label": str(labels[index]) if labels is not None else "sample",
        })
    return result


def _cluster_metrics(matrix, labels):
    values = np.asarray(labels)
    unique = np.unique(values)
    clusters = [value for value in unique if value != -1]
    counts = {str(value): int((values == value).sum()) for value in unique}
    valid = values != -1
    valid_indexes = np.flatnonzero(valid)
    x, y = matrix[valid_indexes], values[valid_indexes]
    usable = len(np.unique(y)) > 1 and len(np.unique(y)) < len(y)
    scores = {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    if usable:
        if len(x) > 2000:
            rng = np.random.default_rng(42)
            ix = np.sort(rng.choice(len(x), 2000, replace=False))
            x, y = x[ix], y[ix]
        try:
            scores["silhouette"] = round(float(silhouette_score(x, y)), 5)
            scores["davies_bouldin"] = round(float(davies_bouldin_score(x, y)), 5)
            scores["calinski_harabasz"] = round(float(calinski_harabasz_score(x, y)), 5)
        except (ValueError, TypeError):
            pass
    scores.update({"clusters_found": len(clusters), "noise_rows": int((values == -1).sum()),
                   "cluster_sizes": counts})
    return scores


def run_unsupervised(data, task, algorithm, options=None):
    """Run one supported task, returning measured output and visualization points."""
    options = options or {}
    frame, matrix = _prepare(data)
    rows = len(frame)
    if task == "clustering":
        if algorithm == "kmeans":
            estimator = KMeans(n_clusters=bounded_int(options, "n_clusters", 3, 2, min(100, rows - 1)),
                               random_state=bounded_int(options, "seed", 42, 0, 2_147_483_647), n_init=10)
        elif algorithm == "dbscan":
            estimator = DBSCAN(eps=bounded_float(options, "eps", 0.5, 0.01, 1000),
                               min_samples=bounded_int(options, "min_samples", 5, 2, 1000))
        elif algorithm == "agglomerative":
            estimator = AgglomerativeClustering(n_clusters=bounded_int(options, "n_clusters", 3, 2, min(100, rows - 1)))
        elif algorithm == "gaussian_mixture":
            estimator = GaussianMixture(n_components=bounded_int(options, "n_clusters", 3, 2, min(100, rows - 1)),
                                        random_state=bounded_int(options, "seed", 42, 0, 2_147_483_647),
                                        reg_covar=1e-6)
        else:
            raise ValueError("Choose K-Means, DBSCAN, Agglomerative, or Gaussian mixture clustering.")
        labels = estimator.fit_predict(matrix) if hasattr(estimator, "fit_predict") else estimator.fit(matrix).predict(matrix)
        scores = _cluster_metrics(matrix, labels)
        coordinates = PCA(n_components=2, random_state=42).fit_transform(matrix) if matrix.shape[1] > 1 else np.column_stack([matrix[:, 0], np.zeros(rows)])
        return {"task": task, "algorithm": algorithm, "rows": rows, "features": list(frame.columns),
                "metrics": scores, "plot_title": "2D PCA view colored by assigned cluster",
                "plot_points": _plot_points(coordinates, labels),
                "notes": ["PCA coordinates are only a 2D view; distances and overlap can change after projection.",
                          "Internal cluster scores do not establish real-world usefulness."]}

    if task == "dimensionality_reduction":
        if rows > MAX_EMBEDDING_ROWS:
            raise ValueError(f"Dimensionality reduction is limited to {MAX_EMBEDDING_ROWS:,} rows per run.")
        if algorithm == "pca":
            if matrix.shape[1] < 2:
                raise ValueError("PCA visualization needs at least two input features.")
            estimator = PCA(n_components=2, random_state=42)
            coordinates = estimator.fit_transform(matrix)
            metrics = {"explained_variance_ratio": [round(float(value), 6) for value in estimator.explained_variance_ratio_],
                       "total_explained_variance": round(float(estimator.explained_variance_ratio_.sum()), 6),
                       "reconstruction_mse_2d": round(float(np.mean((matrix - estimator.inverse_transform(coordinates)) ** 2)), 6)}
            note = "PCA is a linear projection. Explained variance describes the retained variance, not task accuracy."
        elif algorithm == "tsne":
            if rows < 6:
                raise ValueError("t-SNE needs at least 6 rows for this workflow.")
            perplexity = bounded_float(options, "perplexity", min(5.0, max(2.0, (rows - 1) / 3)), 1, min(100, rows - 1))
            coordinates = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto",
                               random_state=bounded_int(options, "seed", 42, 0, 2_147_483_647),
                               max_iter=750).fit_transform(matrix)
            metrics = {"trustworthiness": round(float(trustworthiness(matrix, coordinates, n_neighbors=min(5, max(1, (rows - 1) // 2)))), 6),
                       "perplexity": perplexity}
            note = "t-SNE emphasizes local neighborhoods; axis values, global distances, and cluster sizes are not directly interpretable."
        elif algorithm == "umap":
            try:
                import umap
            except ImportError as exc:
                raise ValueError("UMAP is optional and is not installed. Install it with `py -3.13 -m pip install -r requirements-optional.txt`.") from exc
            neighbors = bounded_int(options, "n_neighbors", min(15, rows - 1), 2, min(100, rows - 1))
            coordinates = umap.UMAP(n_components=2, n_neighbors=neighbors, random_state=42).fit_transform(matrix)
            metrics = {"trustworthiness": round(float(trustworthiness(matrix, coordinates, n_neighbors=min(5, max(1, (rows - 1) // 2)))), 6),
                       "n_neighbors": neighbors}
            note = "UMAP aims to preserve local structure; the 2D layout is not a proof of natural classes or global distances."
        else:
            raise ValueError("Choose PCA, t-SNE, or UMAP.")
        return {"task": task, "algorithm": algorithm, "rows": rows, "features": list(frame.columns),
                "metrics": metrics, "plot_title": f"2D {algorithm.upper()} embedding", "plot_points": _plot_points(coordinates),
                "notes": [note]}

    if task == "anomaly_detection":
        if algorithm == "isolation_forest":
            estimator = IsolationForest(n_estimators=100,
                                        contamination=bounded_float(options, "contamination", 0.05, 0.001, 0.5),
                                        random_state=bounded_int(options, "seed", 42, 0, 2_147_483_647), n_jobs=1)
        elif algorithm == "local_outlier_factor":
            neighbors = bounded_int(options, "n_neighbors", min(20, rows - 1), 2, min(100, rows - 1))
            estimator = LocalOutlierFactor(n_neighbors=neighbors, contamination=bounded_float(options, "contamination", 0.05, 0.001, 0.5))
        elif algorithm == "one_class_svm":
            estimator = OneClassSVM(nu=bounded_float(options, "contamination", 0.05, 0.001, 0.5),
                                    gamma="scale", cache_size=256)
        else:
            raise ValueError("Choose Isolation Forest, Local Outlier Factor, or One-Class SVM.")
        labels = estimator.fit_predict(matrix)
        scores = (-estimator.negative_outlier_factor_ if hasattr(estimator, "negative_outlier_factor_")
                  else -estimator.score_samples(matrix))
        offset = np.asarray(getattr(estimator, "offset_", [])).reshape(-1)
        coordinates = PCA(n_components=2, random_state=42).fit_transform(matrix) if matrix.shape[1] > 1 else np.column_stack([matrix[:, 0], np.zeros(rows)])
        return {"task": task, "algorithm": algorithm, "rows": rows, "features": list(frame.columns),
                "metrics": {"normal_rows": int((labels == 1).sum()), "anomaly_rows": int((labels == -1).sum()),
                            "score_min": round(float(np.min(scores)), 6), "score_median": round(float(np.median(scores)), 6),
                            "score_max": round(float(np.max(scores)), 6),
                            "threshold": round(float(-offset[0]), 6) if len(offset) else None},
                "plot_title": "2D PCA view colored by anomaly decision",
                "plot_points": _plot_points(coordinates, labels),
                "notes": ["Anomaly scores are model-specific and their scale is not comparable across algorithms.",
                          "An unusual row is not automatically an error or a harmful event."]}

    raise ValueError("Choose clustering, dimensionality reduction, or anomaly detection.")


def bounded_int(options, key, default, minimum, maximum):
    try:
        value = int(options.get(key, default))
    except (TypeError, ValueError):
        raise ValueError(f"{key.replace('_', ' ').title()} must be a whole number.")
    if value < minimum or value > maximum:
        raise ValueError(f"{key.replace('_', ' ').title()} must be between {minimum} and {maximum}.")
    return value


def bounded_float(options, key, default, minimum, maximum):
    try:
        value = float(options.get(key, default))
    except (TypeError, ValueError):
        raise ValueError(f"{key.replace('_', ' ').title()} must be a number.")
    if not np.isfinite(value) or value < minimum or value > maximum:
        raise ValueError(f"{key.replace('_', ' ').title()} must be between {minimum} and {maximum}.")
    return value
